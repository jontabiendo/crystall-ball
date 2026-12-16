#!/usr/bin/env node
// Crystal Ball on AWS. Two stacks:
//
//   CrystalBallSetup  made once, by hand, from AWS CloudShell (see infra/README.md):
//                     the GitHub deploy role, the model-files bucket and the image repo.
//   CrystalBall       everything the app runs on; deployed by GitHub Actions on every
//                     push to main, with -c imageTag=<commit> naming the API image.
import { App } from "aws-cdk-lib";
import { CrystalBallSetupStack } from "../lib/setup-stack.ts";
import { CrystalBallStack } from "../lib/app-stack.ts";

const app = new App();
const env = {
  account: process.env.CDK_DEFAULT_ACCOUNT,
  region: process.env.CDK_DEFAULT_REGION ?? "us-east-1",
};

new CrystalBallSetupStack(app, "CrystalBallSetup", {
  env,
  githubRepo: app.node.getContext("githubRepo"),
  githubEnvironment: app.node.getContext("githubEnvironment"),
});

// The app stack needs a built API image and front end, so it's only added when
// the deploy workflow passes an image tag. That lets the setup stack be deployed
// from CloudShell without building anything.
const imageTag = app.node.tryGetContext("imageTag");
if (imageTag) {
  new CrystalBallStack(app, "CrystalBall", { env, imageTag });
}
