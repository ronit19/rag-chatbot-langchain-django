from rest_framework import serializers
class ChatRequestSerializer(serializers.Serializer):
    query = serializers.CharField()
    top_k = serializers.IntegerField(required=False, default=None)
    conversation_id = serializers.CharField(required=False, allow_null=True, default=None)
