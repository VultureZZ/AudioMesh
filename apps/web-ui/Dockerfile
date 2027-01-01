# syntax=docker/dockerfile:1.7
FROM node:24-alpine AS builder
WORKDIR /app
COPY apps/web-ui/package.json apps/web-ui/package-lock.json ./
RUN npm ci
COPY apps/web-ui ./
RUN npm run build

FROM nginx:1.27-alpine
COPY apps/web-ui/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD wget -qO- http://127.0.0.1/ >/dev/null || exit 1
