variable "region" {
  description = "AWS region for the state bucket and the app."
  type        = string
  default     = "us-east-1"
}

variable "name" {
  description = "Prefix for every resource in this project."
  type        = string
  default     = "rntn-sentiment"
}

variable "github_repository" {
  description = "owner/repo allowed to assume the deploy role."
  type        = string
  default     = "kc3/rntn-sentiment"
}

variable "state_bucket_name" {
  description = "Override the state bucket name (default tfstate-<account>-<region>)."
  type        = string
  default     = null
}

variable "create_github_oidc_provider" {
  description = "Set false if this AWS account already has the GitHub OIDC provider (one per account)."
  type        = bool
  default     = true
}
