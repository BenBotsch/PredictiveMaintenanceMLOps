# The API writes one JSON line per request; the alarms are metric filters over those lines.
resource "aws_sns_topic" "alarms" {
  name = "${var.name}-alarms"
}

resource "aws_sns_topic_subscription" "email" {
  topic_arn = aws_sns_topic.alarms.arn
  protocol  = "email"
  endpoint  = var.alert_email
}

resource "aws_cloudwatch_log_metric_filter" "errors" {
  name           = "${var.name}-5xx"
  log_group_name = aws_cloudwatch_log_group.api.name
  pattern        = "{ $.event = \"request\" && $.status >= 500 }"

  metric_transformation {
    name      = "ServerErrors"
    namespace = var.name
    value     = "1"
  }
}

resource "aws_cloudwatch_log_metric_filter" "latency" {
  name           = "${var.name}-latency"
  log_group_name = aws_cloudwatch_log_group.api.name
  pattern        = "{ $.event = \"request\" && $.route = \"/predict\" }"

  metric_transformation {
    name      = "PredictMilliseconds"
    namespace = var.name
    value     = "$.duration_ms"
  }
}

resource "aws_cloudwatch_metric_alarm" "errors" {
  alarm_name          = "${var.name}-server-errors"
  namespace           = var.name
  metric_name         = aws_cloudwatch_log_metric_filter.errors.metric_transformation[0].name
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 0
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alarms.arn]
}

# The same 250 ms as the Prometheus alert of the Helm chart.
resource "aws_cloudwatch_metric_alarm" "latency" {
  alarm_name          = "${var.name}-predict-p95"
  namespace           = var.name
  metric_name         = aws_cloudwatch_log_metric_filter.latency.metric_transformation[0].name
  extended_statistic  = "p95"
  period              = 300
  evaluation_periods  = 1
  threshold           = 250
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alarms.arn]
}

# Warns by mail; it does not stop anything. It covers the whole account.
resource "aws_budgets_budget" "monthly" {
  name         = "${var.name}-monthly"
  budget_type  = "COST"
  limit_amount = var.budget_usd
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
  }
}
