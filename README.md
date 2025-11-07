# 🤖 Chatbot Académico

Un chatbot inteligente desarrollado en Python que responde preguntas sobre información académica universitaria basándose en un archivo de texto. Incluye integración con OpenAI y una interfaz web moderna.

## 📋 Características

- **Búsqueda semántica**: Utiliza técnicas de procesamiento de lenguaje natural (TF-IDF) para encontrar respuestas relevantes
- **Integración OpenAI**: Opcionalmente usa GPT para generar respuestas más naturales y contextuales
- **Interfaz web moderna**: Aplicación web con HTML/CSS/JavaScript que se ejecuta en el navegador
- **Procesamiento en español**: Optimizado para entender y responder en español
- **Interfaz interactiva**: Modo de chat conversacional fácil de usar (consola y web)
- **Búsqueda inteligente**: Encuentra la información más relevante basándose en la similitud semántica

## 🚀 Instalación

1. **Clonar o descargar el proyecto**

2. **Instalar las dependencias**:
```bash
pip install -r requirements.txt
```

3. **Configurar OpenAI (Opcional)**:
   - Crea un archivo `.env` en la raíz del proyecto
   - Agrega tu API key de OpenAI:
   ```
   OPENAI_API_KEY=tu_api_key_aqui
   USE_OPENAI=true
   ARCHIVO_TXT=informacion_academica.txt
   ```
   - Puedes obtener tu API key en: https://platform.openai.com/api-keys
   - Si no configuras OpenAI, el chatbot funcionará solo con búsqueda local

4. **Preparar el archivo de información académica**:
   - El proyecto incluye un archivo de ejemplo: `informacion_academica.txt`
   - Puedes reemplazarlo con tu propio archivo de texto con información académica

## 💻 Uso

### 🌐 Modo Web (Recomendado)

1. **Iniciar el servidor Flask**:
```bash
python app.py
```

2. **Abrir en el navegador**:
   - Abre tu navegador y ve a: `http://localhost:5000`
   - ¡Listo! Ya puedes chatear con el bot desde la interfaz web

3. **Configurar puerto personalizado** (opcional):
   - Crea un archivo `.env` y agrega: `PORT=8080`
   - O ejecuta: `PORT=8080 python app.py`

### 💻 Modo Consola (Línea de comandos)

**Uso básico (con archivo por defecto)**:
```bash
python chatbot.py
```

**Especificar un archivo personalizado**:
```bash
python chatbot.py mi_archivo.txt
```

### Ejemplo de conversación
```
🤖 Chatbot Académico - Universidad
============================================================

¡Hola! Soy tu asistente académico. Puedo responder preguntas sobre
información de la universidad basándome en el documento cargado.

Escribe 'salir' o 'exit' para terminar la conversación.

Tú: ¿Cuáles son los requisitos de admisión?

🤖 Chatbot: Para ingresar a la universidad, los estudiantes deben cumplir con los siguientes requisitos:

- Tener título de bachiller o equivalente
- Presentar examen de admisión (ICFES o examen institucional)
...

Tú: salir
```

## 📝 Formato del archivo de texto

El archivo de texto debe contener información académica organizada en párrafos. El chatbot funciona mejor cuando la información está separada por párrafos (doble salto de línea) o cuando cada idea está en un párrafo separado.

Ejemplo:
```
TÍTULO DE SECCIÓN

Contenido del primer párrafo con información detallada.

Contenido del segundo párrafo con más información.
```

## 🔧 Tecnologías Utilizadas

- **Python 3.7+**
- **Flask**: Framework web para la aplicación
- **OpenAI API**: Para generar respuestas con IA (opcional)
- **scikit-learn**: Para vectorización TF-IDF y cálculo de similitud coseno
- **NLTK**: Para procesamiento de lenguaje natural y tokenización
- **NumPy**: Para operaciones matemáticas
- **HTML/CSS/JavaScript**: Interfaz web moderna y responsive

## 📚 Funcionalidades Técnicas

- **Preprocesamiento de texto**: Normalización, eliminación de caracteres especiales
- **Vectorización TF-IDF**: Convierte texto en vectores numéricos para comparación
- **Búsqueda por similitud coseno**: Encuentra los párrafos más relevantes a la pregunta
- **Stopwords en español**: Filtra palabras comunes para mejorar la búsqueda
- **Integración híbrida**: Combina búsqueda local con generación de respuestas con OpenAI
- **API RESTful**: Endpoints para integración con otras aplicaciones
- **Interfaz responsive**: Diseño adaptable a diferentes tamaños de pantalla

## 🎯 Ejemplos de Preguntas

El chatbot puede responder preguntas como:
- "¿Cuáles son los programas académicos disponibles?"
- "¿Cuánto cuesta la matrícula?"
- "¿Qué requisitos necesito para ingresar?"
- "¿Cuáles son los horarios de la biblioteca?"
- "¿Hay programas de becas disponibles?"
- "¿Cómo puedo contactar a la universidad?"

## ⚙️ Personalización

### Configuración del Chatbot

Puedes modificar el archivo `chatbot.py` para ajustar:
- El número de resultados mostrados (`top_k` en el método `buscar_respuesta`)
- El umbral mínimo de similitud (actualmente 0.1)
- Los parámetros del vectorizador TF-IDF
- Los mensajes de bienvenida y despedida

### Configuración de la Aplicación Web

En el archivo `app.py` puedes ajustar:
- El modelo de OpenAI (por defecto: `gpt-3.5-turbo`)
- El número de tokens máximo en las respuestas
- La temperatura del modelo (creatividad de las respuestas)
- El puerto del servidor Flask

### Personalizar la Interfaz Web

Modifica `templates/index.html` para:
- Cambiar colores y estilos
- Ajustar el diseño responsive
- Agregar nuevas funcionalidades al frontend

## 📄 Licencia

Este proyecto es de código abierto y está disponible para uso educativo.

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Si encuentras algún error o tienes sugerencias, no dudes en reportarlas.

---

Desarrollado con ❤️ para facilitar el acceso a información académica universitaria.

