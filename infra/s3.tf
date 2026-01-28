resource "aws_s3_bucket" "data" {
  bucket = "${var.project}-data-${var.region}"

  versioning {
    enabled = true
  }

  lifecycle_rule {
    id      = "cleanup"
    enabled = true

    noncurrent_version_expiration {
      days = 30
    }
  }
}
