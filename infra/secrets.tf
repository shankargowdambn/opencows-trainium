resource "aws_secretsmanager_secret" "projection_key" {
name = "opencows/projection-matrix"
}