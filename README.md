# Videoteca

Recibe enlaces de YouTube, TikTok e Instagram, guarda la transcripción en Postgres y la expone a Claude por MCP.

```
POST /videos  ->  cola  ->  subtítulos o Gemini  ->  Postgres  <-  MCP  <-  Claude
```

## Desplegar

1. Crea una base en [Neon](https://neon.com) y copia su cadena de conexión.
2. Crea una clave en [Google AI Studio](https://aistudio.google.com).
3. En [Render](https://dashboard.render.com): New > Blueprint, elige este repositorio y pega
   `DATABASE_URL` y `GEMINI_API_KEY`. Render genera `APP_KEY`.
4. Copia `APP_KEY` desde la pestaña Environment, abre la URL del servicio y pégala.
5. Toca "Mostrar URL para Claude" y agrégala en Claude como conector personalizado.

La URL del MCP funciona como una contraseña. Si se filtra, cambia `APP_KEY` y vuelve a conectarlo.

## Usar la API

```bash
curl -X POST https://TU-SERVICIO.onrender.com/videos \
  -H "x-api-key: $APP_KEY" -H "content-type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=ID"}'
```

También: `GET /videos`, `GET /videos/{id}`, `GET /buscar?q=palabras`, `GET` y `POST /categorias`,
`PATCH /videos/{id}` con `{"categoria": "GTA"}`.

Los videos nuevos se clasifican solos entre las categorías existentes, salvo que indiques una.
