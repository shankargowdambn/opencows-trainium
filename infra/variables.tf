variable "region" {
  description = "AWS region"
  type        = string
  default     = "ap-south-1"
}

variable "project" {
  type    = string
  default = "opencows"
}

variable "trainium_instance_type" {
  type    = string
  default = "trn1.2xlarge"
}
