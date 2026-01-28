# Infrastructure Bootstrap

This directory provides the **minimum infra layer** to:
- Prove the repo works on a clean machine
- Gate before Trainium usage

## Usage

1. Launch any EC2 (t3.small is enough)
2. Use ec2_user_data.sh as user-data
3. Instance will:
   - Install deps
   - Clone repo
   - Run smoke tests

Only proceed to Trainium if this succeeds.

## Deployment Commands
```shell
cd infra
terraform init
terraform apply -var="region=ap-south-1"
```
