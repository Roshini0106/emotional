import torch

print("GPU available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    !pip install -q transformers accelerate gradio opencv-python pillow
from transformers import pipeline

emotion_model = pipeline(
    "image-classification",
    model="dima806/facial_emotions_image_detection"
)

print("Emotion model loaded successfully!")
!pip install -q transformers accelerate gradio
!pip install -q sentence-transformers faiss-cpu
!pip install -q opencv-python pillow
!pip install -q transformers accelerate gradio
!pip install -q sentence-transformers faiss-cpu
!pip install -q opencv-python pillow
from google.colab import files

uploaded = files.upload()
documents = [
    """
    Facial expression: happy

    Observable signs may include smiling and raised cheeks.
    The system should describe this as an apparent facial expression,
    not as a guaranteed internal emotional state.

    Suggested response:
    Your facial expression appears cheerful at the moment.
    """,

    """
    Facial expression: sad

    Observable signs may include a downturned mouth or lowered facial
    features. Facial expression alone cannot determine a person's
    actual emotional state.

    Suggested response:
    Your facial expression appears subdued at the moment.
    """,

    """
    Facial expression: angry

    Observable signs may include tightened facial muscles or a
    furrowed brow. The system must not assume that the person is
    actually angry based only on facial appearance.

    Suggested response:
    Your facial expression appears tense at the moment.
    """,

    """
    Facial expression: surprised

    Observable signs may include raised eyebrows and widened eyes.
    Facial expression recognition provides an estimate and should not
    be treated as a certain reading of internal emotion.

    Suggested response:
    Your facial expression appears surprised.
    """,

    """
    Facial expression: neutral

    A neutral expression generally has fewer obvious expressive
    features. A neutral facial expression does not indicate what a
    person is actually feeling internally.

    Suggested response:
    Your facial expression appears neutral at the moment.
    """,

    """
    About Emotion Mirror AI

    Emotion Mirror AI analyzes visible facial expressions using a
    pretrained computer vision model. It provides an estimated
    expression label and confidence score. The system does not know
    a person's private thoughts or true internal emotional state.
    """
]
from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

embeddings = embedding_model.encode(
    documents,
    convert_to_numpy=True
)

print(embeddings.shape)
import faiss
import numpy as np

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(
    np.array(embeddings).astype("float32")
)

print("FAISS database created!")
print("Documents stored:", index.ntotal)
def retrieve_information(query, k=2):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    )

    distances, indices = index.search(
        np.array(query_embedding).astype("float32"),
        k
    )

    retrieved = []

    for i in indices[0]:
        retrieved.append(documents[i])

    return retrieved
results = retrieve_information(
    "What should I say when the expression looks happy?"
)

for result in results:
    print(result)
    print("=" * 50)
def emotion_analysis(image):

    results = emotion_model(image)

    best = results[0]

    expression = best["label"]
    confidence = best["score"]

    query = f"""
    The facial expression detected by the system is {expression}.
    Give an appropriate explanation for this observable expression.
    """

    retrieved = retrieve_information(query, k=2)

    explanation = retrieved[0]

    return expression, confidence, explanation
expression, confidence, explanation = emotion_analysis(image)

print("Expression:", expression)
print("Confidence:", round(confidence * 100, 2), "%")
print("\nRAG Information:")
print(explanation)
import gradio as gr

def emotion_mirror(image):

    if image is None:
        return "No image", "Please provide a camera image.", ""

    expression, confidence, explanation = emotion_analysis(image)

    result = f"""
    🪞 Expression: {expression.upper()}

    📊 Confidence: {confidence * 100:.1f}%
    """

    return result, explanation, "Analysis completed successfully."
app = gr.Interface(
    fn=emotion_mirror,

    inputs=gr.Image(
        sources=["webcam", "upload"],
        type="pil",
        label="📷 Camera"
    ),

    outputs=[
        gr.Textbox(label="🪞 Emotion Mirror"),
        gr.Textbox(label="📚 RAG Explanation"),
        gr.Textbox(label="Status")
    ],

    title="🪞 Emotion Mirror AI",
    description="AI-powered facial-expression analysis with RAG."
)

app.launch(share=True)
Colab notebook detected. To show errors in colab notebook, set debug=True in launch()
* Running on public URL: https://53162488ce86da15b6.gradio.live

print("Knowledge base created:", len(documents), "documents")
