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

variable "github_repository_with_ids" {
  description = <<-EOT
    The same repository in GitHub's immutable-ID subject format, owner@<owner_id>/repo@<repo_id>.
    Get the IDs with: gh api repos/OWNER/REPO --jq '"\(.owner.login)@\(.owner.id)/\(.name)@\(.id)"'
  EOT
  type        = string
  default     = "kc3@3487529/rntn-sentiment@1485331743"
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

variable "alert_email" {
  description = "Recipient of the account-wide budget alerts. Empty = no account budget."
  type        = string
  default     = ""
}

variable "account_budget_usd" {
  description = "Monthly limit for the whole AWS account (all projects together)."
  type        = number
  default     = 20
}
