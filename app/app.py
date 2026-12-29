from html import escape
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

# Load credentials before answer.py initialises any clients.
load_dotenv(Path(__file__).with_name(".env"), override=True)

from answer import answer_question
from access import authenticate, company_for_consultant, require_login_configuration


def format_context(context):
    result = "<h2 style='color: #ff7800;'>Relevant Context</h2>\n\n"
    for doc in context:
        source = escape(str(doc.metadata.get("source", "Unknown source")))
        result += f"<span style='color: #ff7800;'>Source: {source}</span>\n\n"
        result += doc.page_content + "\n\n"
    return result


def message_text(content):
    """Gradio 6 can return a list of text blocks even for a single question."""
    if isinstance(content, str):
        return content
    return "\n".join(block["text"] for block in content if block["type"] == "text")


def put_message_in_chatbot(message, history, request: gr.Request):
    company_for_consultant(request.username if request else None)
    if not message or not message.strip():
        raise gr.Error("Please enter a question.")
    return "", (history or []) + [{"role": "user", "content": message.strip()}]

def chat(history, request: gr.Request):
    username = request.username if request else None
    company_for_consultant(username)
    # Keep the current question separate so it is sent only once.
    last_message = message_text(history[-1]["content"])
    prior = [
        {"role": item["role"], "content": message_text(item["content"])}
        for item in history[:-1]
    ]
    answer, context = answer_question(last_message, prior, consultant=username)
    return history + [{"role": "assistant", "content": answer}], format_context(context)


def main():
    require_login_configuration()
    theme = gr.themes.Soft(font=["Inter", "system-ui", "sans-serif"])

    with gr.Blocks(title="Ferrari Expert Assistant") as ui:
        gr.Markdown("# Ferrari Expert Assistant\nConsultant access: Ferrari recruitment documents only.")

        with gr.Row():
            with gr.Column(scale=1):
                chatbot = gr.Chatbot(
                    label="💬 Conversation",
                    height=600,
                    buttons=["copy"],
                )
                message = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask about a driver's teams, results or experience...",
                    show_label=False,
                )

        with gr.Column(scale=1):
                context_markdown = gr.Markdown(
                    label="📚 Retrieved Context",
                    value="*Retrieved context will appear here*",
                    container=True,
                    height=600,
                )

        message.submit(
            put_message_in_chatbot,
            inputs=[message, chatbot],
            outputs=[message, chatbot],
        ).success(chat, inputs=chatbot, outputs=[chatbot, context_markdown])

    ui.launch(inbrowser=True, theme=theme, auth=authenticate)


if __name__ == "__main__":
    main()
