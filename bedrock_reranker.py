
import os
from functools import cached_property
from typing import Optional
from lancedb.rerankers import Reranker

import pyarrow as pa


class BedrockReranker(Reranker):
    """
    Reranks the results using AWS Bedrock rerank models through LiteLLM.
    
    This reranker uses LiteLLM's rerank endpoint to access AWS Bedrock's
    reranking models (such as Cohere's rerank models available on Bedrock).

    Parameters
    ----------
    model_name : str, default "bedrock/arn:aws:bedrock:us-west-2::foundation-model/amazon.rerank-v1:0"
        The name of the Bedrock rerank model to use (must be full ARN for rerank endpoint).
    column : str, default "text"
        The name of the column to use as input to the rerank model.
    return_score : str, default "relevance"
        options are "relevance" or "all". Only "relevance" is supported for now.
    top_n : int, default 10
        The maximum number of results to return after reranking.
    aws_access_key_id : str, default None
        AWS access key ID. If None, will use AWS credential chain.
    aws_secret_access_key : str, default None
        AWS secret access key. If None, will use AWS credential chain.
    aws_region_name : str, default None
        AWS region name. If None, will use AWS_REGION_NAME or AWS_DEFAULT_REGION.
    """

    def __init__(
        self,
        model_name: str = "bedrock/arn:aws:bedrock:us-west-2::foundation-model/amazon.rerank-v1:0",
        column: str = "text",
        return_score="relevance",
        top_n: int = 10,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_region_name: Optional[str] = None,
    ):
        super().__init__(return_score)
        self.model_name = model_name
        self.column = column
        self.top_n = top_n
        self.aws_access_key_id = aws_access_key_id
        self.aws_secret_access_key = aws_secret_access_key
        self.aws_region_name = aws_region_name
        
        # Set up AWS credentials if provided
        self._setup_aws_credentials()

    def _setup_aws_credentials(self):
        """Set up AWS credentials if provided, otherwise rely on environment/IAM roles."""
        if self.aws_access_key_id:
            os.environ["AWS_ACCESS_KEY_ID"] = self.aws_access_key_id
        if self.aws_secret_access_key:
            os.environ["AWS_SECRET_ACCESS_KEY"] = self.aws_secret_access_key
        if self.aws_region_name:
            os.environ["AWS_REGION_NAME"] = self.aws_region_name
        
        # Set default region if none specified
        if not os.environ.get("AWS_REGION_NAME") and not os.environ.get("AWS_DEFAULT_REGION"):
            os.environ["AWS_REGION_NAME"] = "us-west-2"

    def _rerank(self, result_set: pa.Table, query: str):
        result_set = self._handle_empty_results(result_set)
        if len(result_set) == 0:
            return result_set
            
        docs = result_set[self.column].to_pylist()
        
        # Use LiteLLM's rerank endpoint
        response = self._client.rerank(
            model=self.model_name,
            query=query,
            documents=docs,
            top_n=min(len(docs), self.top_n)
        )
        
        # Extract reranked documents and scores
        reranked_docs = []
        scores = []
        
        for result in response.results:
            # Handle both dict and object response formats
            if isinstance(result, dict):
                index = result.get('index', 0)
                score = result.get('relevance_score', 0.0)
                # Use original document text by index
                reranked_docs.append(docs[index])
                scores.append(score)
            else:
                # Handle object format
                index = getattr(result, 'index', 0)
                score = getattr(result, 'relevance_score', 0.0)
                if hasattr(result, 'document') and hasattr(result.document, 'text'):
                    reranked_docs.append(result.document.text)
                else:
                    reranked_docs.append(docs[index])
                scores.append(score)
        
        # If we have fewer results than original, pad with remaining documents
        if len(reranked_docs) < len(docs):
            used_indices = set()
            for result in response.results:
                if isinstance(result, dict):
                    used_indices.add(result.get('index', 0))
                else:
                    used_indices.add(getattr(result, 'index', 0))
            
            for i, doc in enumerate(docs):
                if i not in used_indices:
                    reranked_docs.append(doc)
                    scores.append(0.0)  # Give remaining docs a score of 0
        
        # Replace the column with reranked docs
        result_set = result_set.drop(self.column)
        result_set = result_set.append_column(
            self.column, pa.array(reranked_docs, type=pa.string())
        )
        
        # Add the relevance scores
        result_set = result_set.append_column(
            "_relevance_score", pa.array(scores, type=pa.float32())
        )

        return result_set

    def rerank_hybrid(
        self,
        query: str,
        vector_results: pa.Table,
        fts_results: pa.Table,
    ):
        if self.score == "all":
            combined_results = self._merge_and_keep_scores(vector_results, fts_results)
        else:
            combined_results = self.merge_results(vector_results, fts_results)
        combined_results = self._rerank(combined_results, query)
        
        if self.score == "relevance":
            combined_results = self._keep_relevance_score(combined_results)


        return combined_results

    def rerank_vector(self, query: str, vector_results: pa.Table):
        vector_results = self._rerank(vector_results, query)
        if self.score == "relevance":
            vector_results = vector_results.drop_columns(["_distance"])
        vector_results = vector_results.sort_by([("_relevance_score", "descending")])
        return vector_results

    def rerank_fts(self, query: str, fts_results: pa.Table):
        fts_results = self._rerank(fts_results, query)
        if self.score == "relevance":
            fts_results = fts_results.drop_columns(["_score"])
        fts_results = fts_results.sort_by([("_relevance_score", "descending")])
        return fts_results

    @cached_property
    def _client(self):
        litellm = attempt_import_or_raise("litellm")
        
        # Validate AWS credentials are available (either from params or environment)
        has_access_key = self.aws_access_key_id or os.environ.get("AWS_ACCESS_KEY_ID")
        has_secret_key = self.aws_secret_access_key or os.environ.get("AWS_SECRET_ACCESS_KEY")
        
        if not has_access_key or not has_secret_key:
            # Check if we might be using IAM roles or other credential methods
            import boto3
            try:
                # Try to get credentials from boto3's credential chain
                session = boto3.Session()
                credentials = session.get_credentials()
                if not credentials:
                    raise ValueError(
                        "AWS credentials not found. Either set AWS_ACCESS_KEY_ID and "
                        "AWS_SECRET_ACCESS_KEY environment variables, pass them as "
                        "parameters, or configure AWS credentials through IAM roles, "
                        "AWS credentials file, or other AWS credential methods."
                    )
            except Exception as e:
                raise ValueError(
                    f"Failed to obtain AWS credentials: {e}. Please ensure AWS "
                    "credentials are properly configured."
                )
        
        return litellm

