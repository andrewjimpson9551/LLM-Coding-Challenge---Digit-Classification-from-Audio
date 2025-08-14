.PHONY: help install install-dev test lint format clean train predict demo setup-dirs

# Default target
help:
	@echo "Available commands:"
	@echo "  install      - Install production dependencies"
	@echo "  install-dev  - Install development dependencies"
	@echo "  setup-dirs   - Create necessary directories"
	@echo "  test         - Run tests"
	@echo "  lint         - Run linting checks"
	@echo "  format       - Format code with black"
	@echo "  clean        - Clean build artifacts"
	@echo "  train        - Train the model"
	@echo "  predict      - Run prediction demo"
	@echo "  demo         - Run interactive demo"

# Installation
install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install -e .[dev]

# Setup
setup-dirs:
	python src/config/config.py

# Testing
test:
	python tests/test_setup.py
	python -m pytest tests/ -v

# Code quality
lint:
	flake8 src/ scripts/ tests/
	mypy src/ scripts/

format:
	black src/ scripts/ tests/
	isort src/ scripts/ tests/

# Cleaning
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf __pycache__/
	rm -rf src/__pycache__/
	rm -rf src/*/__pycache__/
	rm -rf tests/__pycache__/
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} +

# Training and inference
train:
	python scripts/train.py

predict:
	python scripts/predict.py --model_path models/checkpoints/best_model.pth --live

demo:
	python scripts/demo.py

# Quick start
quick-start: setup-dirs install train
	@echo "Quick start completed! Model trained and ready for inference."

# Development workflow
dev-setup: setup-dirs install-dev
	@echo "Development environment setup complete!"

# Production build
build: clean
	python setup.py sdist bdist_wheel

# Docker (if needed)
docker-build:
	docker build -t audio-digit-classification .

docker-run:
	docker run -it --rm audio-digit-classification

# Documentation
docs:
	cd docs && make html

# Performance testing
benchmark:
	python scripts/predict.py --model_path models/checkpoints/best_model.pth --benchmark

# Model evaluation
evaluate:
	python scripts/predict.py --model_path models/checkpoints/best_model.pth --evaluate

# Data processing
process-data:
	python scripts/process_data.py

# Model conversion (for deployment)
convert-model:
	python scripts/convert_model.py

# Security check
security-check:
	bandit -r src/ scripts/

# Full CI pipeline
ci: install-dev lint test security-check
	@echo "CI pipeline completed successfully!"
