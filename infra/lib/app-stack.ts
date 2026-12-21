import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { CfnOutput, Duration, RemovalPolicy, Stack, StackProps } from "aws-cdk-lib";
import * as cloudfront from "aws-cdk-lib/aws-cloudfront";
import * as origins from "aws-cdk-lib/aws-cloudfront-origins";
import * as cloudwatch from "aws-cdk-lib/aws-cloudwatch";
import * as cwActions from "aws-cdk-lib/aws-cloudwatch-actions";
import * as ecr from "aws-cdk-lib/aws-ecr";
import * as lambda from "aws-cdk-lib/aws-lambda";
import * as logs from "aws-cdk-lib/aws-logs";
import * as s3 from "aws-cdk-lib/aws-s3";
import * as s3deploy from "aws-cdk-lib/aws-s3-deployment";
import * as sns from "aws-cdk-lib/aws-sns";
import { Construct } from "constructs";
import { IMAGE_REPO } from "./names.ts";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

interface AppProps extends StackProps {
  /** Tag of the API image in ECR, the commit being deployed */
  imageTag: string;
  /**
   * Cap on API copies running at once. Off by default: new AWS accounts may start
   * with a total Lambda limit of 10, and AWS won't let a function reserve any of it
   * until that limit is raised. Pass -c reservedConcurrency=5 once it is.
   */
  reservedConcurrency?: number;
}

/**
 * Crystal Ball itself: the API on Lambda, the front end in S3, one CloudFront
 * address in front of both, and alarms that email through an SNS topic.
 */
export class CrystalBallStack extends Stack {
  constructor(scope: Construct, id: string, props: AppProps) {
    super(scope, id, props);
    const reserved = this.node.tryGetContext("reservedConcurrency") ?? props.reservedConcurrency;

    // ---- API: the FastAPI container on Lambda --------------------------------
    const apiLogs = new logs.LogGroup(this, "ApiLogs", {
      retention: logs.RetentionDays.TWO_WEEKS,
      removalPolicy: RemovalPolicy.DESTROY,
    });
    const api = new lambda.DockerImageFunction(this, "Api", {
      description: "Crystal Ball API (FastAPI + LightGBM)",
      code: lambda.DockerImageCode.fromEcr(ecr.Repository.fromRepositoryName(this, "ApiImages", IMAGE_REPO), {
        tagOrDigest: props.imageTag,
      }),
      architecture: lambda.Architecture.X86_64,
      memorySize: 1024,
      timeout: Duration.seconds(30),
      logGroup: apiLogs,
      reservedConcurrentExecutions: reserved === undefined ? undefined : Number(reserved),
    });
    // AWS_IAM means only CloudFront (signing with origin access control) can call it.
    const apiUrl = api.addFunctionUrl({ authType: lambda.FunctionUrlAuthType.AWS_IAM });

    // ---- Front end: static files in a private bucket ------------------------
    const site = new s3.Bucket(this, "Site", {
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      encryption: s3.BucketEncryption.S3_MANAGED,
      enforceSSL: true,
      removalPolicy: RemovalPolicy.DESTROY,
      autoDeleteObjects: true,
    });

    // S3 doesn't serve index.html for folder paths, so /showcase/ is rewritten here.
    const indexPages = new cloudfront.Function(this, "IndexPages", {
      runtime: cloudfront.FunctionRuntime.JS_2_0,
      code: cloudfront.FunctionCode.fromInline(`
function handler(event) {
  var req = event.request;
  if (req.uri === "/showcase") {
    return { statusCode: 301, statusDescription: "Moved", headers: { location: { value: "/showcase/" } } };
  }
  if (req.uri.endsWith("/")) req.uri += "index.html";
  return req;
}`),
    });

    const distribution = new cloudfront.Distribution(this, "Cdn", {
      comment: "Crystal Ball",
      defaultRootObject: "index.html",
      priceClass: cloudfront.PriceClass.PRICE_CLASS_100,
      defaultBehavior: {
        origin: origins.S3BucketOrigin.withOriginAccessControl(site),
        viewerProtocolPolicy: cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
        cachePolicy: cloudfront.CachePolicy.CACHING_OPTIMIZED,
        functionAssociations: [{ function: indexPages, eventType: cloudfront.FunctionEventType.VIEWER_REQUEST }],
      },
      additionalBehaviors: {
        "/api/*": {
          origin: origins.FunctionUrlOrigin.withOriginAccessControl(apiUrl),
          viewerProtocolPolicy: cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
          allowedMethods: cloudfront.AllowedMethods.ALLOW_ALL,
          cachePolicy: cloudfront.CachePolicy.CACHING_DISABLED,
          originRequestPolicy: cloudfront.OriginRequestPolicy.ALL_VIEWER_EXCEPT_HOST_HEADER,
        },
      },
    });

    // Uploads web/dist (the React app) and docs/showcase, then clears CloudFront's cache.
    new s3deploy.BucketDeployment(this, "SiteFiles", {
      destinationBucket: site,
      sources: [
        s3deploy.Source.asset(path.join(repoRoot, "web/dist")),
        s3deploy.Source.asset(path.join(repoRoot, "docs"), { exclude: ["**", "!showcase", "!showcase/**"] }),
      ],
      distribution,
      distributionPaths: ["/*"],
      memoryLimit: 512,
    });

    // ---- Monitoring ----------------------------------------------------------
    // Subscribe your email to this topic in the SNS console; the address stays out of the repo.
    const alerts = new sns.Topic(this, "Alerts", { topicName: "crystal-ball-alerts", displayName: "Crystal Ball alerts" });
    const notify = new cwActions.SnsAction(alerts);
    const fiveMin = Duration.minutes(5);

    const cdnMetric = (metricName: string, statistic = "Average") =>
      new cloudwatch.Metric({
        namespace: "AWS/CloudFront",
        metricName,
        dimensionsMap: { DistributionId: distribution.distributionId, Region: "Global" },
        statistic,
        period: fiveMin,
        region: "us-east-1", // CloudFront metrics live here whatever the stack's region
      });

    const alarms: cloudwatch.Alarm[] = [
      new cloudwatch.Alarm(this, "ApiErrors", {
        alarmDescription: "The API raised an error",
        metric: api.metricErrors({ period: fiveMin, statistic: "Sum" }),
        threshold: 1,
        evaluationPeriods: 1,
        comparisonOperator: cloudwatch.ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
        treatMissingData: cloudwatch.TreatMissingData.NOT_BREACHING,
      }),
      new cloudwatch.Alarm(this, "ApiThrottles", {
        alarmDescription: "Requests were turned away because too many ran at once",
        metric: api.metricThrottles({ period: fiveMin, statistic: "Sum" }),
        threshold: 1,
        evaluationPeriods: 1,
        comparisonOperator: cloudwatch.ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
        treatMissingData: cloudwatch.TreatMissingData.NOT_BREACHING,
      }),
      new cloudwatch.Alarm(this, "ApiSlow", {
        alarmDescription: "95% of API calls took longer than 5 seconds",
        metric: api.metricDuration({ period: fiveMin, statistic: "p95" }),
        threshold: 5000,
        evaluationPeriods: 3,
        datapointsToAlarm: 2,
        treatMissingData: cloudwatch.TreatMissingData.NOT_BREACHING,
      }),
    ];
    // CloudFront reports its metrics only in us-east-1, and an alarm can only watch
    // metrics in its own region, so this alarm exists only when the stack is there.
    // Elsewhere the dashboard still shows the error rate, and the health check
    // workflow catches a site that's down.
    if (this.region === "us-east-1") {
      alarms.push(
        new cloudwatch.Alarm(this, "SiteErrors", {
          alarmDescription: "More than 5% of requests to the site failed with a server error",
          metric: cdnMetric("5xxErrorRate"),
          threshold: 5,
          evaluationPeriods: 2,
          treatMissingData: cloudwatch.TreatMissingData.NOT_BREACHING,
        }),
      );
    }
    for (const alarm of alarms) {
      alarm.addAlarmAction(notify);
      alarm.addOkAction(notify);
    }

    new cloudwatch.Dashboard(this, "Dashboard", {
      dashboardName: "CrystalBall",
      widgets: [
        [
          new cloudwatch.GraphWidget({
            title: "API calls and errors",
            left: [api.metricInvocations({ period: fiveMin }), api.metricErrors({ period: fiveMin })],
            width: 12,
          }),
          new cloudwatch.GraphWidget({
            title: "API response time (ms)",
            left: [
              api.metricDuration({ period: fiveMin, statistic: "p50" }),
              api.metricDuration({ period: fiveMin, statistic: "p95" }),
            ],
            width: 12,
          }),
        ],
        [
          new cloudwatch.GraphWidget({
            title: "Site requests",
            left: [cdnMetric("Requests", "Sum")],
            width: 12,
          }),
          new cloudwatch.GraphWidget({
            title: "Site error rate (%)",
            left: [cdnMetric("4xxErrorRate"), cdnMetric("5xxErrorRate")],
            width: 12,
          }),
        ],
        [new cloudwatch.AlarmStatusWidget({ title: "Alarms", alarms, width: 24 })],
      ],
    });

    new CfnOutput(this, "SiteUrl", { value: `https://${distribution.distributionDomainName}` });
    new CfnOutput(this, "AlertsTopicArn", { value: alerts.topicArn });
    new CfnOutput(this, "DashboardName", { value: "CrystalBall" });
  }
}
