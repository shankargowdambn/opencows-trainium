resource "aws_vpc" "opencows" {
cidr_block = "10.0.0.0/16"
}


resource "aws_subnet" "private" {
vpc_id = aws_vpc.opencows.id
cidr_block = "10.0.1.0/24"
}