# Ferrari consultant demo

Run `python app/app.py` in the environment containing Gradio, Chroma and LiteLLM.
Log in as `consultant` using `CONSULTANT_PASSWORD` from `app/.env`.
Choose a new password there as needed. Startup refuses an empty or missing password.

The server maps this account to Ferrari in `access.py`. The browser and model
cannot choose another company. Both retrieval searches filter by company before
reranking or answer generation. Records without a company are excluded.

The existing CV import folder belongs to Ferrari. Ingestion adds company metadata
to every chunk and replaces only Ferrari records, preserving other companies.
Do not put another company's documents in this folder. For future teams, add
separate trusted ingestion sources and authenticated account mappings.

`python app/tag_ferrari_documents.py` tags only unassigned records from the two
known demo CV source paths, without regenerating embeddings or changing an
existing company assignment. It has already been run for this checkout.

Run isolation tests with `python -m unittest discover -s app -p 'test_*.py'`.
Tests use a temporary Chroma database and make no model API calls.

This is a local demonstration with one account. Hosted deployment needs HTTPS,
individual accounts through an identity provider, and restricted database/file
access. Application operators and configured AI providers still process the data.
