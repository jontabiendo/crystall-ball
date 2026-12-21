# Crystal Ball on AWS

The live app runs on AWS as a small serverless setup, written as AWS CDK code in TypeScript:

```
browser ──▶ CloudFront ──┬── /*      ──▶ S3 bucket (React app, /showcase case study)
                         └── /api/*  ──▶ Lambda function URL (FastAPI container from ECR)
```

- **API:** `api/Dockerfile.lambda` is the normal API image plus the
  [AWS Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter), so
  FastAPI and uvicorn run unchanged. The trained model files are baked into the image.
  1024 MB of memory, 30-second timeout.
- **Front end:** `web/dist` and `docs/showcase` in a private S3 bucket.
- **One address:** CloudFront serves both, so the browser never makes a cross-site call
  and no CORS setup is needed. Both origins are private: CloudFront signs its requests
  with origin access control, which is why the front end sends an
  `x-amz-content-sha256` header on its one POST.
- **Deploys:** `.github/workflows/deploy.yml` runs after CI passes on `main`. GitHub
  gets short-lived AWS credentials through OIDC; no AWS keys are stored in GitHub.
- **Monitoring:** CloudWatch alarms for API errors, throttles and slow responses (plus
  CloudFront server errors when the stack is in us-east-1, the only region where
  CloudFront reports metrics) email through the `crystal-ball-alerts` SNS topic; a
  `CrystalBall` CloudWatch dashboard; API logs kept 14 days; and
  `.github/workflows/health.yml` checks the live site every 6 hours.

| Stack | Made by | Holds |
|---|---|---|
| `CrystalBallSetup` | You, once, from AWS CloudShell | GitHub OIDC provider, deploy role, model-files bucket, image repo |
| `CrystalBall` | The deploy workflow, every push to `main` | Lambda, S3 site bucket, CloudFront, alarms, dashboard, SNS topic |

## Cost

At portfolio traffic, $0 while the AWS free credits last, then roughly $0.15 to $0.30 a
month, almost all of it image storage in ECR (the repo keeps the last 3 images). Lambda,
CloudFront, the CloudWatch alarms and logs, and SNS emails stay inside AWS's always-free
allowances at this size. Set the budget alert below before anything else.

## One-time setup

1. **AWS account.** Create one at aws.amazon.com and choose the free plan. Turn on MFA
   for the root login, then create an admin user for everyday use (IAM Identity Center)
   and sign in as that user from here on.
2. **Budget alert.** In Billing and Cost Management, open Budgets, create a monthly cost
   budget of $5, and add email alerts at 80% of actual spend and 100% of forecast spend.
3. **Setup stack.** In the AWS console, switch the region to US East (N. Virginia),
   open CloudShell (the terminal icon at the top) and run:

   ```bash
   git clone https://github.com/jontabiendo/crystall-ball.git
   cd crystall-ball/infra
   npm ci
   npx cdk bootstrap
   npx cdk deploy CrystalBallSetup
   ```

   The stacks go to whichever region the console is set to when you open CloudShell.
   Note the `DeployRoleArn` and `ModelsBucket` values it prints at the end.
4. **Model files.** In the S3 console, open the `crystal-ball-models-…` bucket, create a
   folder named `flights`, and upload `bundle.joblib`, `route_stats.parquet` and
   `metrics.json` from your `models/flights/`. (If you skip this, deploys serve the
   synthetic model and say so in the app.)
5. **GitHub settings** for this repo:
   - Settings → Environments → New environment `production`; under Deployment branches,
     allow only `main`.
   - Settings → Secrets and variables → Actions → Variables: add `AWS_ROLE_ARN` (the
     `DeployRoleArn` value) and `AWS_REGION`, the region you ran step 3 in (for
     example `us-east-1` for N. Virginia or `us-east-2` for Ohio). Neither is a secret.
     The deploy stops with a clear message if the two don't match.
6. **First deploy.** Merge to `main`, or run the Deploy workflow from the Actions tab.
   The run's summary shows the site address (`https://….cloudfront.net`).
7. **Alerts.** In the SNS console, open the `crystal-ball-alerts` topic, create an email
   subscription to your address, and confirm it from the email AWS sends. Then add the
   site address as a third Actions variable, `APP_URL`, to turn on the 6-hourly health
   check.

## Day to day

- Every push to `main` that passes CI deploys. Pull requests only run CI.
- To serve a newly trained model, upload the three files to the same `flights/` folder
  and run the Deploy workflow.
- To roll back, revert the commit on `main`, or run Deploy on an earlier commit.
- The free plan ends after 6 months or when the credits run out. Move the account to the
  paid plan before then to keep the site up.
- New AWS accounts may start with a total Lambda limit of 10 concurrent runs, which also
  caps runaway cost. Once AWS raises it, cap the API with
  `-c reservedConcurrency=5` on the `cdk deploy` line.

## Tearing it down

From CloudShell in `infra/`: `npx cdk destroy CrystalBall`, then
`npx cdk destroy CrystalBallSetup`. The model bucket and image repo are kept on purpose;
empty and delete them in the console if you want them gone.
