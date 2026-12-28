# Deploying to AWS

This creates a Lambda function, a Lex V2 bot with a `live` alias, and their IAM roles.
No Docker or SAM is needed. The template passes `cfn-lint` but has **not yet been deployed
to a real account**.

## Before you start

- An AWS account and the [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html),
  signed in (`aws configure` or `aws configure sso`).
- A region that offers Lex V2, for example `us-east-1`.
- A trained model: `lambda_fn\model.json` (created by `train.py`).

AWS may charge for Lex requests, Lambda invocations and S3 storage.

## 1. Create a bucket for the code (once)

Bucket names are global, so pick your own.

```powershell
aws s3 mb s3://YOUR-BUCKET-NAME --region us-east-1
```

## 2. Package and deploy

```powershell
aws cloudformation package --template-file infra/template.yaml --s3-bucket YOUR-BUCKET-NAME --output-template-file packaged.yaml --region us-east-1
```
```powershell
aws cloudformation deploy --template-file packaged.yaml --stack-name trading-bot --capabilities CAPABILITY_IAM --region us-east-1
```
```powershell
aws cloudformation describe-stacks --stack-name trading-bot --query "Stacks[0].Outputs" --output table --region us-east-1
```

## 3. Test

```powershell
aws lexv2-runtime recognize-text --bot-id BOT_ID --bot-alias-id ALIAS_ID --locale-id en_US --session-id test1 --text "recommend a high risk portfolio" --region us-east-1
```

## 4. Point Streamlit at Lex

Use the `LexBotId` and `LexBotAliasId` outputs. The identity running the app needs
`lex:RecognizeText` on the bot alias.

```powershell
$env:LEX_BOT_ID = "BOT_ID"
```
```powershell
$env:LEX_BOT_ALIAS_ID = "ALIAS_ID"
```
```powershell
$env:AWS_DEFAULT_REGION = "us-east-1"
```
```powershell
.venv\Scripts\python -m streamlit run app/streamlit_app.py
```

## Updating

- **New data or model:** run `train.py --refresh`, then repeat step 2.
- **Bot wording or intents:** the `live` alias points at a published bot version, which does
  not change on its own. Rename the `BotVersion` resource in the template (for example
  `BotVersion2`, and update the alias reference) so a new version is published.

## Removing everything

```powershell
aws cloudformation delete-stack --stack-name trading-bot --region us-east-1
```
```powershell
aws s3 rb s3://YOUR-BUCKET-NAME --force
```
