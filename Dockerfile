# Fast code-layer update on top of verified pre-baked base image (9351003)
FROM ghcr.io/jimmykim8/jpop-cover-runpod:9351003

COPY handler.py /app/handler.py
COPY start.sh /app/start.sh
RUN sed -i 's/\r$//' /app/start.sh && chmod +x /app/start.sh

WORKDIR /app
ENTRYPOINT []
CMD ["/app/start.sh"]
