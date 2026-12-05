# infra/ — AWS CDK application (Python)

Production infrastructure as code: Kinesis stream (`locus-signals`, 8
shards), DynamoDB tables (incidents, dedup keys, consumer checkpoints,
`locus-gold-online`), S3 `locus-lake` bucket, SQS DLQs, Bedrock access, and
least-privilege IAM — mirroring the local LocalStack topology. Implemented
in Phase 2 (task 11) as `app.py` plus `stacks/{stream,tables,storage,queues}.py`.
