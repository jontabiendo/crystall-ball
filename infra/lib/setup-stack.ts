import { CfnOutput, Duration, RemovalPolicy, Stack, StackProps } from "aws-cdk-lib";
import * as ecr from "aws-cdk-lib/aws-ecr";
import * as iam from "aws-cdk-lib/aws-iam";
import * as s3 from "aws-cdk-lib/aws-s3";
import { Construct } from "constructs";
import { IMAGE_REPO, modelsBucketName } from "./names.ts";

interface SetupProps extends StackProps {
  /** owner/name of the GitHub repo allowed to deploy */
  githubRepo: string;
  /** GitHub environment that deploy jobs must run in */
  githubEnvironment: string;
}

/**
 * The pieces that must exist before GitHub Actions can deploy anything:
 * the OIDC trust between GitHub and AWS, the role deploys run as, the private
 * bucket for the trained model files, and the repo for API images.
 */
export class CrystalBallSetupStack extends Stack {
  constructor(scope: Construct, id: string, props: SetupProps) {
    super(scope, id, props);

    const provider = new iam.OpenIdConnectProvider(this, "GitHubOidc", {
      url: "https://token.actions.githubusercontent.com",
      clientIds: ["sts.amazonaws.com"],
    });

    // Only jobs from this repo, running in the production environment (which only
    // main may use), can take on this role. No AWS keys are stored in GitHub.
    const role = new iam.Role(this, "GitHubDeployRole", {
      roleName: "crystal-ball-github-deploy",
      description: "Assumed by GitHub Actions to deploy Crystal Ball",
      maxSessionDuration: Duration.hours(1),
      assumedBy: new iam.WebIdentityPrincipal(provider.openIdConnectProviderArn, {
        StringEquals: {
          "token.actions.githubusercontent.com:aud": "sts.amazonaws.com",
          "token.actions.githubusercontent.com:sub": `repo:${props.githubRepo}:environment:${props.githubEnvironment}`,
        },
      }),
    });

    // CloudFormation changes go through CDK's own deploy roles, made by `cdk bootstrap`.
    role.addToPolicy(
      new iam.PolicyStatement({
        actions: ["sts:AssumeRole"],
        resources: [`arn:${this.partition}:iam::${this.account}:role/cdk-*`],
      }),
    );

    const models = new s3.Bucket(this, "Models", {
      bucketName: modelsBucketName(this.account),
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      encryption: s3.BucketEncryption.S3_MANAGED,
      enforceSSL: true,
      versioned: true,
      lifecycleRules: [{ noncurrentVersionExpiration: Duration.days(30) }],
      removalPolicy: RemovalPolicy.RETAIN,
    });
    models.grantRead(role);

    const repo = new ecr.Repository(this, "ApiImages", {
      repositoryName: IMAGE_REPO,
      imageScanOnPush: true,
      // Keeps storage, the main running cost, to a few images.
      lifecycleRules: [{ description: "Keep the last 3 images", maxImageCount: 3 }],
      removalPolicy: RemovalPolicy.RETAIN,
    });
    repo.grantPullPush(role);
    iam.Grant.addToPrincipal({
      grantee: role,
      actions: ["ecr:GetAuthorizationToken"],
      resourceArns: ["*"],
    });

    new CfnOutput(this, "DeployRoleArn", { value: role.roleArn, description: "Set as the AWS_ROLE_ARN variable in GitHub" });
    new CfnOutput(this, "ModelsBucket", { value: models.bucketName, description: "Upload models/flights/* to flights/ here" });
    new CfnOutput(this, "ImageRepoUri", { value: repo.repositoryUri });
  }
}
