variable "farm_id" {
  type = string
}


resource "aws_iam_role_policy" "farm_policy" {
  role = aws_iam_role.infer_role.id


  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["s3:GetObject"],
      Resource = "arn:aws:s3:::opencows/${var.farm_id}/*"
    }]
  })
}