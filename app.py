#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aplicación Flask para el Chatbot Académico con integración OpenAI
"""

import os
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from chatbot import ChatbotAcademico
import openai

# Cargar variables de entorno
load_dotenv()

app = Flask(__name__)
CORS(app)

# Configuración
ARCHIVO_TXT = os.getenv('ARCHIVO_TXT', 'informacion_academica.txt')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
USE_OPENAI = os.getenv('USE_OPENAI', 'true').lower() == 'true'

# Inicializar chatbot
try:
    chatbot = ChatbotAcademico(ARCHIVO_TXT)
    print(f"✅ Chatbot inicializado correctamente con archivo: {ARCHIVO_TXT}")
except Exception as e:
    print(f"❌ Error al inicializar chatbot: {e}")
    chatbot = None

# Configurar OpenAI si está disponible
if USE_OPENAI and OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY
    print("✅ OpenAI configurado correctamente")
elif USE_OPENAI:
    print("⚠️  OpenAI habilitado pero no se encontró OPENAI_API_KEY en .env")


@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')


@app.route('/api/chat', methods=['POST'])
def chat():
    """Endpoint para procesar mensajes del chat"""
    try:
        data = request.json
        pregunta = data.get('message', '').strip()

        if not pregunta:
            return jsonify({'error': 'El mensaje no puede estar vacío'}), 400

        if not chatbot:
            return jsonify({'error': 'Chatbot no inicializado'}), 500

        # Verificar si es saludo o conversación general
        es_saludo = chatbot.es_saludo_o_conversacion_general(pregunta)

        # Buscar información relevante en el documento (aumentar top_k para mejor cobertura)
        resultados = chatbot.buscar_respuesta(pregunta, top_k=5)
        contexto = "\n\n".join([parrafo for parrafo, _ in resultados])
        tiene_contexto = len(resultados) > 0

        # Si OpenAI está disponible, intentar usarlo para respuestas más naturales
        if USE_OPENAI and OPENAI_API_KEY:
            try:
                # Usar OpenAI para todas las respuestas (con o sin contexto)
                respuesta = generar_respuesta_openai(
                    pregunta, contexto, es_saludo, tiene_contexto)
            except Exception as e:
                # Si falla OpenAI, usar respuesta local como fallback
                error_msg = str(e)
                if 'insufficient_quota' in error_msg or '429' in error_msg:
                    # No mostrar error al usuario, solo usar modo local silenciosamente
                    respuesta = chatbot.generar_respuesta(pregunta)
                else:
                    # Para otros errores, también usar modo local
                    respuesta = chatbot.generar_respuesta(pregunta)
        else:
            # Usar respuesta basada solo en búsqueda local
            respuesta = chatbot.generar_respuesta(pregunta)

        return jsonify({
            'response': respuesta,
            'context_found': len(resultados) > 0
        })

    except Exception as e:
        return jsonify({'error': f'Error al procesar la consulta: {str(e)}'}), 500


def generar_respuesta_openai(pregunta: str, contexto: str, es_saludo: bool = False, tiene_contexto: bool = False) -> str:
    """
    Genera una respuesta usando OpenAI basándose en el contexto del documento

    Args:
        pregunta: Pregunta del usuario
        contexto: Contexto relevante extraído del documento
        es_saludo: Indica si es un saludo o conversación general
        tiene_contexto: Indica si se encontró información relevante en el documento

    Returns:
        Respuesta generada por OpenAI
    """
    try:
        # Obtener información general del documento para contexto adicional
        info_general = chatbot.documento_completo[:2000] if hasattr(
            chatbot, 'documento_completo') else ""

        # Si es saludo, crear un prompt más general y amigable
        if es_saludo:
            prompt = f"""Eres un asistente académico amigable y profesional de una universidad. 
              El usuario te ha saludado o iniciado una conversación casual.

              Responde de manera cálida, amigable y profesional en español. Preséntate brevemente y menciona que puedes ayudar con información sobre:
              - Programas académicos y carreras disponibles
              - Requisitos de admisión y proceso de inscripción
              - Matrículas, pagos y costos
              - Horarios y calendario académico
              - Becas, ayudas financieras y créditos educativos
              - Biblioteca, laboratorios y recursos disponibles
              - Servicios estudiantiles (médico, psicológico, bienestar)
              - Prácticas profesionales
              - Graduación y títulos

              Mantén un tono conversacional pero profesional. Usa emojis de forma moderada si es apropiado (máximo 1-2 emojis).

              MENSAJE DEL USUARIO: {pregunta}

              RESPUESTA:"""

        # Si hay contexto del documento, usarlo como fuente principal
        elif tiene_contexto and contexto:
            prompt = f"""Eres un asistente académico especializado en información universitaria. 
              Tu función es ayudar a estudiantes y personas interesadas en información sobre la universidad.

              INFORMACIÓN ESPECÍFICA ENCONTRADA EN LA BASE DE DATOS:
              {contexto}

              INFORMACIÓN GENERAL ADICIONAL (para contexto):
              {info_general[:500] if info_general else "No disponible"}

              INSTRUCCIONES CRÍTICAS:
              1. Responde SIEMPRE en español de manera clara, concisa y profesional
              2. NUNCA copies literalmente el texto del documento. REFORMULA y REESCRIBE la información de manera natural y conversacional
              3. Basa tu respuesta PRINCIPALMENTE en la información específica proporcionada arriba
              4. Si la pregunta pide una LISTA (ej: "listar programas", "qué programas ofrecen"), extrae TODOS los elementos mencionados en el contexto y preséntalos de forma clara y organizada
              5. Si la pregunta es sobre CONTACTO o cómo escribir/comunicarse, busca información de contacto en el contexto o proporciona información general sobre cómo contactar universidades
              6. Mantén un tono amigable, educativo y profesional
              7. Estructura la respuesta de forma clara: usa viñetas, listas numeradas o párrafos cortos según sea apropiado
              8. Si la información no está completa, indica qué información SÍ tienes disponible
              9. Sé preciso y no inventes información que no esté en el documento proporcionado
              10. IMPORTANTE: Transforma el texto del documento en una respuesta conversacional y natural, no lo copies tal cual

              PREGUNTA DEL USUARIO: {pregunta}

              RESPUESTA (reformula la información de manera natural y conversacional):"""

        # Sin contexto pero pregunta académica - usar conocimiento general + información disponible
        else:
            prompt = f"""Eres un asistente académico especializado en información universitaria. 
              El usuario ha hecho una pregunta pero no encontraste información específica en la base de datos de la universidad.

              INFORMACIÓN GENERAL DISPONIBLE DE LA UNIVERSIDAD:
              {info_general[:1000] if info_general else "Información general sobre universidades"}

              INSTRUCCIONES:
              1. Responde SIEMPRE en español de manera amigable, profesional y útil
              2. Si la pregunta es sobre temas universitarios generales (cómo funciona una universidad, qué son las becas, etc.), puedes responder con conocimiento general sobre universidades
              3. Si la pregunta es muy específica de esta universidad y no tienes la información, sé honesto pero útil:
                - Indica amablemente que no tienes esa información específica en la base de datos
                - Ofrece información general sobre el tema si es relevante
                - Sugiere temas relacionados sobre los que SÍ puedes ayudar basándote en la información disponible
              4. Mantén un tono positivo, educativo y profesional
              5. Puedes mencionar que para información muy específica, el usuario puede contactar directamente a la universidad

              TEMAS SOBRE LOS QUE PUEDES AYUDAR (basado en información disponible):
              - Programas académicos y carreras
              - Requisitos de admisión y proceso de inscripción
              - Matrículas, pagos y costos
              - Horarios y calendario académico
              - Becas, ayudas financieras y créditos educativos
              - Biblioteca, laboratorios y recursos
              - Servicios estudiantiles
              - Prácticas profesionales
              - Graduación y títulos

              PREGUNTA DEL USUARIO: {pregunta}

              RESPUESTA:"""

        # Llamar a la API de OpenAI con un prompt más completo
        system_message = """Eres un asistente académico especializado en información universitaria. 
          Tu misión es ayudar a estudiantes, padres y personas interesadas con información sobre la universidad.

          CARACTERÍSTICAS:
          - Eres amigable, profesional y educado
          - Respondes SIEMPRE en español
          - Tienes conocimiento sobre temas universitarios generales
          - Priorizas la información específica de la universidad cuando está disponible
          - Eres honesto cuando no tienes información específica
          - Ofreces alternativas y temas relacionados cuando no puedes responder directamente
          - Usas un tono conversacional pero profesional
          - Puedes usar emojis de forma moderada (1-2 máximo) cuando sea apropiado

          IMPORTANTE: Si no tienes información específica de la universidad, puedes usar conocimiento general sobre universidades para ayudar, pero siempre indica claramente cuando es información general vs. información específica de esta universidad."""

        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {
                    "role": "system",
                    "content": system_message
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=600,
            temperature=0.7
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        # Si falla OpenAI, usar respuesta local
        error_msg = str(e)

        # Detectar errores específicos y dar mensajes más claros
        if 'insufficient_quota' in error_msg or '429' in error_msg:
            print("⚠️  OpenAI: Cuota excedida. Usando respuesta local.")
        elif 'invalid_api_key' in error_msg or '401' in error_msg:
            print("⚠️  OpenAI: API key inválida. Usando respuesta local.")
        else:
            print(
                f"⚠️  Error con OpenAI: {error_msg[:100]}. Usando respuesta local.")

        # Usar respuesta local como fallback
        return chatbot.generar_respuesta(pregunta)


@app.route('/api/health', methods=['GET'])
def health():
    """Endpoint para verificar el estado del servicio"""
    return jsonify({
        'status': 'ok',
        'chatbot_initialized': chatbot is not None,
        'openai_enabled': USE_OPENAI and OPENAI_API_KEY is not None
    })


if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', 'false').lower() == 'true'

    print("\n" + "="*60)
    print("🚀 Iniciando servidor Flask")
    print("="*60)
    print(f"📁 Archivo de datos: {ARCHIVO_TXT}")
    print(
        f"🤖 OpenAI: {'✅ Habilitado' if (USE_OPENAI and OPENAI_API_KEY) else '❌ Deshabilitado'}")
    print(f"🌐 Servidor: http://localhost:{port}")
    print("="*60 + "\n")

    app.run(host='0.0.0.0', port=port, debug=debug)
