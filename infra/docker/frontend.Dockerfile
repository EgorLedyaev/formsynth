# syntax=docker/dockerfile:1.7
# Multi-stage air-gapped friendly Dockerfile for FormSynth frontend (Vite + Nginx)

FROM node:20-alpine AS builder

ARG VITE_API_BASE_URL=http://localhost:8000
ARG NPM_REGISTRY=""

ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}

WORKDIR /src/frontend

COPY frontend/package.json frontend/package-lock.json* /src/frontend/

RUN if [ -n "$NPM_REGISTRY" ]; then \
        npm config set registry "$NPM_REGISTRY"; \
    fi \
    && if [ -f package-lock.json ]; then \
        npm ci --no-audit --no-fund; \
    else \
        npm install --no-audit --no-fund; \
    fi

COPY frontend /src/frontend

RUN npm run build

# --- Runtime stage (static bundle served by Nginx, zero external CDN dependencies) ---
FROM nginx:1.27-alpine AS runtime

RUN cat <<'EOF' > /etc/nginx/conf.d/default.conf
server {
    listen 80;
    server_name _;

    root /usr/share/nginx/html;
    index index.html;

    location /assets/ {
        expires 1y;
        add_header Cache-Control "public, immutable";
        try_files $uri =404;
    }

    location / {
        try_files $uri $uri/ /index.html;
    }
}
EOF

COPY --from=builder /src/frontend/dist /usr/share/nginx/html

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
