# CodePipeline Setup

1. Create GitHub connection in AWS Developer Tools
2. Apply Terraform:

```bash
terraform init
terraform apply
```

3. Pipeline will run tests on every main-branch change

Only green builds may proceed to Trainium jobs.

