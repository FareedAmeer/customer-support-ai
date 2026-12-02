
# Customer Support AI Assistant

An AI-powered customer support application built using a fine-tuned DistilGPT2 decoder-only Transformer model.

The application allows users to enter customer support questions and receive AI-generated responses through an interactive Streamlit interface.

## Project Purpose

The purpose of this project is to develop and deploy a domain-specific AI assistant capable of generating useful responses to customer inquiries.

The model was fine-tuned using a publicly available customer support instruction-response dataset.

## Features

- AI-generated customer support responses
- Fine-tuned DistilGPT2 Transformer model
- Interactive chat interface
- Conversation history
- Clear conversation option
- Hugging Face model integration
- GPU and CPU support

## Model Information

- Model: DistilGPT2
- Architecture: Decoder-Only Transformer
- Framework: PyTorch
- Model Training: Causal Language Modelling
- Fine-tuning: Customer Support Dataset
- Epochs: 1
- Maximum Training Sequence Length: 256

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Streamlit

## Hugging Face Model

The fine-tuned model and tokenizer are hosted on Hugging Face.

Model Repository:

https://huggingface.co/YOUR_HF_USERNAME/customer-support-ai-model

## Project Structure

customer-support-ai/
│
├── app.py
├── requirements.txt
└── README.md

## Installation

Clone the repository:

    git clone https://github.com/YOUR_GITHUB_USERNAME/customer-support-ai.git

Navigate to the project directory:

    cd customer-support-ai

Install dependencies:

    pip install -r requirements.txt

## Run the Application

Start the Streamlit application:

    streamlit run app.py

Open the local URL provided by Streamlit in your browser.

## How to Use

1. Launch the application.
2. Wait for the AI model to load.
3. Enter a customer support question.
4. Receive an AI-generated response.
5. Continue asking questions or clear the conversation.

## Model Limitations

This project is an experimental customer support assistant.

Generated responses may sometimes be inaccurate or irrelevant. Users should verify important information before relying on the responses.

## License

The project uses the DistilGPT2 pretrained model and a publicly available dataset. Refer to their respective repositories for licensing information.
