.PHONY: infra-up infra-down run stop logs lint fmt test load load-headless

infra-up:
	docker compose -f infra/docker-compose.yml up -d

infra-down:
	docker compose -f infra/docker-compose.yml down

run:
	overmind start

stop:
	overmind quit

logs:
	docker compose -f infra/docker-compose.yml logs -f

lint:
	uv run ruff check .
	uv run mypy .

fmt:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest -v

load:
	uv run --with locust locust -f load_tests/locustfile.py --host http://localhost:8001

load-headless:
	mkdir -p load_tests/reports
	uv run --with locust locust -f load_tests/locustfile.py \
		--host http://localhost:8001 --users 10 --spawn-rate 5 \
		--run-time 2m --headless --html load_tests/reports/baseline.html
