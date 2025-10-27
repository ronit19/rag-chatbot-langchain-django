from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .serializers import ChatRequestSerializer
from .services.retrieval_service import RetrievalService
from .services.llm_service import LLMService
import config
import logging
logger = logging.getLogger(__name__)
class ChatAPIView(APIView):
    def post(self, request):
        serializer = ChatRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response({'error': serializer.errors}, status=status.HTTP_400_BAD_REQUEST)
        data = serializer.validated_data
        query = data['query']
        top_k = data.get('top_k') or config.TOP_K_DEFAULT
        try:
            retrieval = RetrievalService()
            docs = retrieval.get_relevant_documents(query, top_k=top_k)
            llm = LLMService()
            response_text = llm.generate_answer(query, docs)
            response_payload = {'response': response_text, 'source_documents': [{'id': d.metadata.get('source', None), 'page_content': d.page_content[:800]} for d in docs]}
            return Response(response_payload, status=status.HTTP_200_OK)
        except Exception as e:
            logger.exception('Error in ChatAPIView')
            return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
