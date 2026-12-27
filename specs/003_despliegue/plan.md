# Plan 003

Ejecutar local y medir. Mantener dependencia de TensorFlow fuera del proceso web solo si una conversión probada permite inferencia equivalente; no cambiar arquitectura a ciegas. Preparar requirements, .gitignore, render.yaml o comandos y README. Para Render configurar streamlit run app.py con --server.address 0.0.0.0 y puerto $PORT; en Windows local usar comando compatible con el shell. Git LFS u otro almacenamiento requiere comprobar permisos y límites. Revisar que licencia del modelo permita compartirlo; no subir datasets INEC redistribuidos sin permiso. Publicación queda pendiente de autorización.

Documentación: https://render.com/docs/web-services y https://render.com/docs/free
