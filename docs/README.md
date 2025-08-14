# Documentation

This directory contains the project documentation.

## Structure

- `api/` - API documentation
- `tutorials/` - Tutorial guides
- `examples/` - Code examples
- `deployment/` - Deployment guides

## Building Documentation

```bash
# Install documentation dependencies
pip install -e .[docs]

# Build documentation
cd docs
make html

# View documentation
open _build/html/index.html
```

## Documentation Sections

### User Guide
- Installation and setup
- Quick start tutorial
- Basic usage examples
- Configuration options

### API Reference
- Complete API documentation
- Class and method references
- Configuration parameters
- Data structures

### Developer Guide
- Contributing guidelines
- Development setup
- Testing procedures
- Code style guide

### Deployment Guide
- Production deployment
- Docker containerization
- Performance optimization
- Monitoring and logging
