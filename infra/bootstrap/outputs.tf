output "deploy_role_arn" {
  description = "Set as the GitHub repository secret AWS_ROLE_ARN."
  value       = aws_iam_role.deploy.arn
}

output "state_bucket" {
  description = "Set as the GitHub repository secret TF_STATE_BUCKET."
  value       = aws_s3_bucket.state.bucket
}

output "github_variables" {
  description = "Not secret. Pipe into: gh variable set -f - --repo <owner/repo>"
  value       = <<-EOT
    AWS_REGION=${var.region}
  EOT
}

# Kept out of plain repository variables: they hold the account ID, and variables print
# unmasked in the logs of a public repository.
output "github_secrets" {
  description = "Pipe into: gh secret set -f - --repo <owner/repo>"
  sensitive   = true
  value       = <<-EOT
    AWS_ROLE_ARN=${aws_iam_role.deploy.arn}
    TF_STATE_BUCKET=${aws_s3_bucket.state.bucket}
  EOT
}
