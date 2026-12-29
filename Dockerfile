# Stage 1: Build the binary
FROM rust:1.87-slim AS builder

WORKDIR /app

# Copy dependency manifests
COPY Cargo.toml Cargo.lock ./

# Create dummy source files to cache dependency compilation
RUN mkdir src tests \
    && echo "fn main() {}" > src/main.rs \
    && echo "" > src/lib.rs \
    && cargo build --release

# Copy actual source code
COPY src ./src
COPY tests ./tests

# Update modification time and build the actual binary
RUN touch src/main.rs src/lib.rs \
    && cargo build --release

# Stage 2: Runtime image
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the compiled binary from the builder stage
COPY --from=builder /app/target/release/rust-chatbot /app/rust-chatbot

# Set entrypoint
ENTRYPOINT ["/app/rust-chatbot"]
