build:
	docker compose build
run:
	docker compose up -d
down:
	docker compose down
psql:
	docker exec -it pg18-vector psql -U postgres -d vectordb
logs:
	docker compose logs -f
ps:
	docker compose ps
cook:
	docker compose down -v --remove-orphans	