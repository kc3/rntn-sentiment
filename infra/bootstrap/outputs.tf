output "deploy_role_arn" {
  description = "Set as the GitHub repository variable AWS_ROLE_ARN."
  value       = aws_iam_role.deploy.arn
}

output "state_bucket" {
  description = "Set as the GitHub repository variable TF_STATE_BUCKET."
  value       = aws_s3_bucket.state.bucket
}

output "github_variables" {
  description = "Paste these into: gh variable set -f - --repo <owner/repo>"
  value       = <<-EOT
    AWS_REGION=${var.region}
    AWS_ROLE_ARN=${aws_iam_role.deploy.arn}
    TF_STATE_BUCKET=${aws_s3_bucket.state.bucket}
  EOT
}
