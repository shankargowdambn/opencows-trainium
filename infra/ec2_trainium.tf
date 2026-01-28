resource "aws_instance" "trainium" {
  ami           = "ami-xxxxxxxx" # Trainium-compatible AMI
  instance_type = var.trainium_instance_type

  iam_instance_profile = aws_iam_instance_profile.trainium_profile.name

  instance_market_options {
    market_type = "spot"
  }

  user_data = file("ec2_user_data.sh")

  tags = {
    Name = "${var.project}-trainium"
  }
}

resource "aws_iam_instance_profile" "trainium_profile" {
  name = "${var.project}-trainium-profile"
  role = aws_iam_role.trainium_role.name
}
