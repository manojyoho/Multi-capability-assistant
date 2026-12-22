
import ollama

# Send a message to the local AI model
response = ollama.chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "user",
            "content": "Hello! Introduce yourself."
        }
    ]
)

# Print the AI response
print(response["message"]["content"])
