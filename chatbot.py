#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chatbot Académico - Sistema de consulta sobre información universitaria
"""

import os
import re
from typing import List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize

# Descargar recursos de NLTK si no están disponibles
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Configurar stopwords en español
try:
    spanish_stopwords = set(stopwords.words('spanish'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    spanish_stopwords = set(stopwords.words('spanish'))


class ChatbotAcademico:
    """Chatbot especializado en información académica universitaria"""
    
    def __init__(self, archivo_txt: str):
        """
        Inicializa el chatbot con un archivo de texto
        
        Args:
            archivo_txt: Ruta al archivo de texto con información académica
        """
        self.archivo_txt = archivo_txt
        self.documento_completo = ""
        self.parrafos = []
        self.vectorizer = None
        self.vectores_documento = None
        
        self._cargar_documento()
        self._procesar_documento()
    
    def _cargar_documento(self):
        """Carga el contenido del archivo de texto"""
        if not os.path.exists(self.archivo_txt):
            raise FileNotFoundError(f"No se encontró el archivo: {self.archivo_txt}")
        
        with open(self.archivo_txt, 'r', encoding='utf-8') as f:
            self.documento_completo = f.read()
        
        if not self.documento_completo.strip():
            raise ValueError("El archivo está vacío")
    
    def _preprocesar_texto(self, texto: str) -> str:
        """
        Preprocesa el texto eliminando caracteres especiales y normalizando
        
        Args:
            texto: Texto a preprocesar
            
        Returns:
            Texto preprocesado
        """
        # Convertir a minúsculas
        texto = texto.lower()
        # Eliminar caracteres especiales pero mantener acentos y ñ
        texto = re.sub(r'[^\w\sáéíóúñü]', ' ', texto)
        # Eliminar espacios múltiples
        texto = re.sub(r'\s+', ' ', texto)
        return texto.strip()
    
    def _procesar_documento(self):
        """Procesa el documento y crea el modelo de búsqueda"""
        # Dividir en párrafos
        self.parrafos = [p.strip() for p in self.documento_completo.split('\n\n') 
                        if p.strip()]
        
        # Si no hay párrafos separados por doble salto de línea, usar oraciones
        if len(self.parrafos) < 2:
            self.parrafos = [s.strip() for s in sent_tokenize(self.documento_completo, language='spanish')
                           if len(s.strip()) > 20]
        
        # Crear vectorizador TF-IDF
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words=list(spanish_stopwords),
            lowercase=True,
            token_pattern=r'\b[a-záéíóúñü]+\b'
        )
        
        # Vectorizar los párrafos
        textos_preprocesados = [self._preprocesar_texto(p) for p in self.parrafos]
        self.vectores_documento = self.vectorizer.fit_transform(textos_preprocesados)
    
    def buscar_respuesta(self, pregunta: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Busca la respuesta más relevante a una pregunta
        
        Args:
            pregunta: Pregunta del usuario
            top_k: Número de resultados a retornar
            
        Returns:
            Lista de tuplas (párrafo, score de similitud)
        """
        # Preprocesar la pregunta
        pregunta_procesada = self._preprocesar_texto(pregunta)
        
        # Expandir la búsqueda con variaciones comunes
        variaciones = [pregunta_procesada]
        
        # Agregar variaciones comunes
        variaciones_dict = {
            'programas': ['carreras', 'estudios', 'ofertas', 'programas académicos'],
            'requisitos': ['requisitos de admisión', 'requisitos', 'requisitos para ingresar'],
            'inscripciones': ['inscripción', 'inscribirse', 'matrícula', 'admisión'],
            'becas': ['ayudas', 'ayudas financieras', 'becas y ayudas'],
            'contacto': ['contactar', 'escribir', 'comunicarse', 'información de contacto', 'teléfono', 'correo'],
            'matrícula': ['pago', 'costos', 'precio', 'cuánto cuesta'],
            'horarios': ['calendario', 'fechas', 'cuándo'],
        }
        
        pregunta_lower = pregunta_procesada.lower()
        for palabra_clave, sinónimos in variaciones_dict.items():
            if palabra_clave in pregunta_lower:
                for sinónimo in sinónimos:
                    variacion = pregunta_procesada.replace(palabra_clave, sinónimo)
                    variaciones.append(variacion)
        
        # Vectorizar todas las variaciones y tomar el mejor resultado
        mejor_similitud = {}
        mejores_indices = []
        
        for variacion in variaciones[:3]:  # Limitar a 3 variaciones para no sobrecargar
            try:
                vector_pregunta = self.vectorizer.transform([variacion])
                similitudes = cosine_similarity(vector_pregunta, self.vectores_documento)[0]
                
                # Obtener los índices de los top_k resultados
                indices_top = similitudes.argsort()[-top_k:][::-1]
                
                # Guardar los mejores resultados
                for idx in indices_top:
                    if similitudes[idx] > 0.05:  # Umbral más bajo para capturar más resultados
                        if idx not in mejor_similitud or similitudes[idx] > mejor_similitud[idx]:
                            mejor_similitud[idx] = float(similitudes[idx])
                            if idx not in mejores_indices:
                                mejores_indices.append(idx)
            except:
                # Si falla una variación, continuar con la siguiente
                continue
        
        # Ordenar por similitud y retornar
        resultados = []
        if mejor_similitud:
            indices_ordenados = sorted(mejores_indices, key=lambda x: mejor_similitud.get(x, 0), reverse=True)
            for idx in indices_ordenados[:top_k]:
                if mejor_similitud.get(idx, 0) > 0.05:
                    resultados.append((self.parrafos[idx], mejor_similitud[idx]))
        
        return resultados
    
    def es_saludo_o_conversacion_general(self, texto: str) -> bool:
        """
        Detecta si el texto es un saludo o conversación general
        
        Args:
            texto: Texto a analizar
            
        Returns:
            True si es saludo o conversación general
        """
        texto_lower = texto.lower().strip()
        
        # Si el texto tiene más de 3 palabras y contiene palabras de acción/intención, no es solo saludo
        palabras = texto_lower.split()
        palabras_accion = ['quiero', 'quisiera', 'necesito', 'dame', 'déjame', 'puedes', 'podrías', 
                          'información', 'escribir', 'contactar', 'saber', 'consultar', 'listar', 
                          'mostrar', 'decir', 'contar']
        
        tiene_intencion = any(palabra in texto_lower for palabra in palabras_accion)
        
        # Si tiene intención específica, no es solo saludo
        if tiene_intencion and len(palabras) > 3:
            return False
        
        saludos_simples = [
            'hola', 'hi', 'hello', 'buenos días', 'buenas tardes', 'buenas noches',
            'buen día', 'saludos', 'qué tal', 'qué onda', 'hey', 'holi', 'holis'
        ]
        
        # Verificar si es SOLO un saludo simple (sin más contenido)
        for saludo in saludos_simples:
            if texto_lower == saludo or texto_lower.startswith(saludo + ' ') and len(palabras) <= 3:
                return True
        
        # Verificar "cómo estás" solo si no hay más contenido
        if ('como estas' in texto_lower or 'cómo estás' in texto_lower) and len(palabras) <= 4:
            return True
        
        conversaciones_generales = [
            'gracias', 'thank you', 'muchas gracias', 'de nada',
            'perdón', 'disculpa', 'lo siento',
            'ok', 'okay', 'vale', 'entendido',
            'adiós', 'hasta luego', 'nos vemos', 'chao', 'bye', 'hasta pronto'
        ]
        
        # Verificar conversaciones generales (solo si es la única palabra/frase)
        for general in conversaciones_generales:
            if texto_lower == general or (texto_lower.startswith(general) and len(palabras) <= 2):
                return True
        
        return False
    
    def obtener_respuesta_saludo(self, texto: str) -> str:
        """
        Genera una respuesta apropiada para saludos y conversaciones generales
        
        Args:
            texto: Texto del usuario
            
        Returns:
            Respuesta apropiada
        """
        texto_lower = texto.lower().strip()
        
        # Respuestas a saludos
        if any(saludo in texto_lower for saludo in ['hola', 'hi', 'hello', 'buenos días', 'buenas tardes', 'buenas noches', 'buen día', 'saludos', 'qué tal', 'como estas', 'cómo estás', 'hey']):
            return "¡Hola! 👋 Me da mucho gusto saludarte. Soy tu asistente académico y estoy aquí para ayudarte con cualquier información sobre la universidad. ¿En qué puedo asistirte hoy?"
        
        # Respuestas a agradecimientos
        if any(palabra in texto_lower for palabra in ['gracias', 'thank you', 'muchas gracias']):
            return "¡De nada! 😊 Estoy aquí para ayudarte. Si tienes más preguntas sobre la universidad, no dudes en consultarme."
        
        # Respuestas a despedidas
        if any(palabra in texto_lower for palabra in ['adiós', 'hasta luego', 'nos vemos', 'chao', 'bye', 'hasta pronto']):
            return "¡Hasta luego! 👋 Fue un placer ayudarte. Si necesitas más información sobre la universidad, estaré aquí cuando regreses."
        
        # Respuestas a disculpas
        if any(palabra in texto_lower for palabra in ['perdón', 'disculpa', 'lo siento']):
            return "No te preocupes, todo está bien. 😊 ¿Hay algo más en lo que pueda ayudarte sobre la universidad?"
        
        # Respuesta genérica para otras conversaciones
        return "¡Hola! Soy tu asistente académico. Puedo ayudarte con información sobre programas académicos, admisiones, matrículas, becas, horarios y mucho más. ¿Qué te gustaría saber?"
    
    def generar_respuesta(self, pregunta: str) -> str:
        """
        Genera una respuesta completa basada en la pregunta
        
        Args:
            pregunta: Pregunta del usuario
            
        Returns:
            Respuesta generada
        """
        # Verificar si es saludo o conversación general
        if self.es_saludo_o_conversacion_general(pregunta):
            return self.obtener_respuesta_saludo(pregunta)
        
        # Buscar información relevante en el documento
        resultados = self.buscar_respuesta(pregunta, top_k=2)
        
        if not resultados:
            return "Lo siento, no encontré información específica sobre tu consulta en la base de datos académica. " \
                   "Sin embargo, puedo ayudarte con información sobre:\n\n" \
                   "📚 Programas académicos\n" \
                   "📋 Requisitos de admisión\n" \
                   "💰 Matrículas y pagos\n" \
                   "📅 Horarios y calendario académico\n" \
                   "🎓 Becas y ayudas financieras\n" \
                   "📖 Biblioteca y recursos\n" \
                   "🏥 Servicios estudiantiles\n\n" \
                   "¿Te gustaría consultar sobre alguno de estos temas?"
        
        # Combinar los mejores resultados
        respuesta = ""
        for i, (parrafo, score) in enumerate(resultados, 1):
            if i == 1:
                respuesta += parrafo
            else:
                respuesta += "\n\n" + parrafo
        
        return respuesta
    
    def chat(self):
        """Inicia el modo interactivo del chatbot"""
        print("=" * 60)
        print("🤖 Chatbot Académico - Universidad")
        print("=" * 60)
        print("\n¡Hola! Soy tu asistente académico. Puedo responder preguntas sobre")
        print("información de la universidad basándome en el documento cargado.")
        print("\nEscribe 'salir' o 'exit' para terminar la conversación.\n")
        
        while True:
            pregunta = input("Tú: ").strip()
            
            if pregunta.lower() in ['salir', 'exit', 'quit', 'q']:
                print("\n¡Hasta luego! Fue un placer ayudarte.")
                break
            
            if not pregunta:
                continue
            
            print("\n🤖 Chatbot:", end=" ")
            respuesta = self.generar_respuesta(pregunta)
            print(respuesta)
            print()


def main():
    """Función principal"""
    import sys
    
    # Nombre del archivo por defecto
    archivo_default = "informacion_academica.txt"
    
    # Verificar si se proporciona un archivo como argumento
    if len(sys.argv) > 1:
        archivo_txt = sys.argv[1]
    else:
        archivo_txt = archivo_default
    
    try:
        chatbot = ChatbotAcademico(archivo_txt)
        chatbot.chat()
    except FileNotFoundError:
        print(f"❌ Error: No se encontró el archivo '{archivo_txt}'")
        print(f"\nPor favor, asegúrate de que el archivo existe o proporciona la ruta correcta.")
        print(f"Uso: python chatbot.py [ruta_al_archivo.txt]")
    except Exception as e:
        print(f"❌ Error: {str(e)}")


if __name__ == "__main__":
    main()

