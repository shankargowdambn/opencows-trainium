resource "aws_codebuild_project" "opencows_ci" {
  name         = "opencows-ci"
  service_role = aws_iam_role.codebuild_role.arn

  artifacts {
    type = "NO_ARTIFACTS"
  }

  environment {
    compute_type = "BUILD_GENERAL1_SMALL"
    image        = "aws/codebuild/standard:7.0"
    type         = "LINUX_CONTAINER"
  }

  source {
    type      = "GITHUB"
    location  = "https://github.com/your-org/opencows-trainium"
    buildspec = "infra/buildspec.yml"
  }
}

