variable "region" {
  type    = string
  default = "us-east-1"
}

variable "name" {
  type    = string
  default = "rntn-sentiment"
}

variable "image_tag" {
  description = "ECR image tag to run (the deploy workflow passes the git SHA)."
  type        = string
}

variable "lambda_memory_mb" {
  description = "More memory = more vCPU = faster Stanza parsing. New accounts are capped at 3008."
  type        = number
  default     = 3008
}

variable "alert_email" {
  description = "Project budget alert recipient. Empty = no budget."
  type        = string
  default     = ""
}

variable "monthly_budget_usd" {
  description = "Monthly limit for resources tagged project=<name>."
  type        = number
  default     = 5
}
