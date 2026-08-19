.PHONY: install bootstrap api dashboard test

install:
	python -m pip install -r requirements.txt

bootstrap:
	python scripts/bootstrap.py

api:
	uvicorn app.main:app --reload

dashboard:
	streamlit run dashboard/app.py

test:
	pytest -q

