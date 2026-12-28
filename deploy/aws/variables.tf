variable "region" {
  type    = string
  default = "eu-central-1"
}

variable "name" {
  description = "Prefix of all resources."
  type        = string
  default     = "pmm"
}

variable "image_tag" {
  description = "Tag of the image in the registry. Tags are immutable."
  type        = string
  default     = "0.4.0"
}

variable "api_key_parameter_arn" {
  description = "ARN of an existing SecureString parameter; the key never enters the state."
  type        = string
}

variable "allowed_cidr" {
  description = "Network that may call the API, for example your address with /32."
  type        = string

  validation {
    condition     = can(cidrhost(var.allowed_cidr, 0)) && var.allowed_cidr != "0.0.0.0/0"
    error_message = "Give one network in CIDR notation, not the whole internet."
  }
}

variable "alert_email" {
  description = "Receives alarms and the budget warning."
  type        = string
}

variable "budget_usd" {
  description = "Monthly cost limit of the account at which mail is sent."
  type        = string
  default     = "10"
}

output "repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "cluster" {
  value = aws_ecs_cluster.api.name
}
