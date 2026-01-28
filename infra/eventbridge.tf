resource "aws_cloudwatch_event_rule" "retrain" {
  name                = "${var.project}-retrain"
  schedule_expression = "rate(15 days)"
}

resource "aws_cloudwatch_event_target" "retrain_target" {
  rule = aws_cloudwatch_event_rule.retrain.name
  arn  = aws_instance.trainium.arn
}
