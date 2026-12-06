"""AWS Lambda entry point (Function URL / API Gateway payload v2).

The static page is served from S3 + CloudFront, so Lambda only handles ``/api/*``.
The model and parser load at import time, during Lambda's init phase.
"""

from mangum import Mangum

from rntn_sentiment.api.app import create_app
from rntn_sentiment.service import SentimentService

app = create_app(SentimentService.from_env(), serve_static=False)
handler = Mangum(app, lifespan="off")
