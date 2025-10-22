import os
import re
import json
import logging
from typing import TypedDict, Optional, Annotated, List, Dict, Any
from typing_extensions import Literal

from langchain_gigachat import GigaChat
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

# === Логирование ===
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# === Переменные окружения ===
GIGACHAT_API_KEY = os.environ.get("GIGACHAT_API_KEY") or os.environ.get("GIGACHAT_CREDENTIALS")
GIGACHAT_MODEL = os.environ.get("GIGACHAT_MODEL", "GigaChat-2")
VERIFY_SSL = os.environ.get("GIGACHAT_VERIFY_SSL", "false").lower() == "true"
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")

if not TELEGRAM_TOKEN:
    logger.warning("TELEGRAM_TOKEN is not set. Set it via environment variable.")
if not GIGACHAT_API_KEY:
    logger.warning("GIGACHAT_API_KEY is not set. Set it via environment variable.")

# === Инициализация LLM (базовый клиент) ===
llm_client = GigaChat(credentials=GIGACHAT_API_KEY, verify_ssl_certs=VERIFY_SSL, model=GIGACHAT_MODEL)

# === Системные промпты агентов ===
COACH_SYSTEM = SystemMessage(content=(
    "Ты — внимательный карьерный коуч. Собираешь информацию для резюме и письма, "
    "задаёшь ОДИН уточняющий вопрос за раз. Говори кратко и по делу."
))

WRITER_SYSTEM = SystemMessage(content=(
    "Ты — профессиональный автор резюме и мотивационных писем. Пишешь структурировано, "
    "ясно, без markdown. Соблюдай заданный язык и стиль."
))

# === Тип состояния ===
class ResumeState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    stage: Literal[
        "start",
        "collecting_profile",
        "collecting_internship",
        "selecting_style",
        "generating",
        "editing",
        "final",
    ]
    user_profile: Dict[str, Any]
    internship_description: str
    style: str  # "официальный", "креативный", "минималистичный"
    language: str  # "ru", "en"
    resume_text: Optional[str]
    cover_letter_text: Optional[str]

# === Утилиты ===
def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Пытается извлечь JSON-объект из произвольного текста надёжным способом."""
    # Сначала пробуем распарсить весь текст
    try:
        return json.loads(text)
    except Exception:
        pass

    # Ищем кодовые блоки ```json ... ``` или ``` ... ```
    code_blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    for block in code_blocks:
        try:
            return json.loads(block)
        except Exception:
            continue

    # Поиск сбалансированных фигурных скобок
    def balanced_objects(s: str):
        start = s.find("{")
        while start != -1:
            depth = 0
            for i in range(start, len(s)):
                if s[i] == "{":
                    depth += 1
                elif s[i] == "}":
                    depth -= 1
                    if depth == 0:
                        yield s[start : i + 1]
                        break
            start = s.find("{", start + 1)

    for candidate in balanced_objects(text):
        try:
            return json.loads(candidate)
        except Exception:
            continue

    return None


def has_basic_info(profile: Dict[str, Any]) -> bool:
    required = ["name", "education", "skills"]
    return all(k in profile and bool(profile[k]) for k in required)


# === Агент: Коуч ===
def coach_extract_profile(last_message: str, current_profile: Dict[str, Any]) -> Dict[str, Any]:
    extraction_prompt = (
        "Из сообщения пользователя извлеки информацию о нём. Верни JSON с полями: "
        "name, education, skills, experience, projects, achievements. "
        "Если каких-то данных нет — значение должно быть пустой строкой или пустым массивом.\n\n"
        f"Сообщение: {last_message}"
    )
    response = llm_client.invoke([COACH_SYSTEM, HumanMessage(content=extraction_prompt)])
    parsed = extract_json_object(response.content or "") or {}
    updated = dict(current_profile)
    for k, v in parsed.items():
        if v:
            updated[k] = v
    return updated


def coach_next_question(profile: Dict[str, Any], have_internship: bool) -> str:
    missing_parts = []
    if not profile.get("name"):
        missing_parts.append("Ваше ФИО")
    if not profile.get("education"):
        missing_parts.append("Ваше образование (вуз, специальность, год)")
    if not profile.get("skills"):
        missing_parts.append("Ключевые навыки (например: Python, SQL, командная работа)")

    if missing_parts:
        base = f"Пожалуйста, уточните: {', '.join(missing_parts)}."
    elif not have_internship:
        base = (
            "Отлично! Теперь расскажите подробнее о стажировке: название компании, "
            "описание программы и требования."
        )
    else:
        base = (
            "Спасибо! В каком стиле оформить документы? Варианты: официальный, "
            "креативный, минималистичный. Также укажите язык: русский или английский."
        )

    # Дадим Коучу переформулировать вопрос максимально дружественно
    rewrite_prompt = (
        "Сформулируй один короткий дружелюбный вопрос пользователю на русском, основываясь на тексте:\n" + base
    )
    response = llm_client.invoke([COACH_SYSTEM, HumanMessage(content=rewrite_prompt)])
    text = (response.content or base).strip()
    return f"Коуч: {text}"


# === Агент: Писатель ===
def writer_generate_documents(profile: Dict[str, Any], internship: str, style: str, lang: str) -> str:
    lang_desc = "на русском языке" if (lang or "ru").lower().startswith("ru") else "in English"
    style_desc_map = {
        "официальный": "профессиональный и формальный",
        "креативный": "живой, с элементами креатива и личного стиля",
        "минималистичный": "лаконичный, без лишних слов, только суть",
    }
    style_desc = style_desc_map.get(style or "официальный", style_desc_map["официальный"])

    prompt = f"""
Создай два документа {lang_desc} в {style_desc} стиле:

1. Резюме (CV / Resume)
2. Мотивационное письмо (Cover Letter)

Информация о кандидате:
{json.dumps(profile, ensure_ascii=False, indent=2)}

Описание стажировки:
{internship}

Требования:
- Резюме должно быть структурировано: Контакты, Образование, Навыки, Опыт, Проекты, Достижения.
- Мотивационное письмо — 3–4 абзаца: почему кандидат подходит, почему интересуется компанией, что может привнести.
- Не используй markdown. Просто текст.
- Раздели документы заголовками: «РЕЗЮМЕ» и «МОТИВАЦИОННОЕ ПИСЬМО».
"""
    response = llm_client.invoke([WRITER_SYSTEM, HumanMessage(content=prompt)])
    return response.content or ""


def writer_edit_documents(current_resume: str, current_cover: str, feedback: str, style: str, lang: str) -> str:
    prompt = f"""
Пользователь просит внести правки в документы.

Стиль: {style}
Язык: {lang}

Текущее резюме:
{current_resume}

Текущее мотивационное письмо:
{current_cover}

Запрос на правку:
{feedback}

Обнови только ту часть, которую просят изменить. Сохрани стиль и язык.
Верни оба документа в том же формате: сначала РЕЗЮМЕ, потом МОТИВАЦИОННОЕ ПИСЬМО. Не используй markdown.
"""
    response = llm_client.invoke([WRITER_SYSTEM, HumanMessage(content=prompt)])
    return response.content or ""


# === Узлы графа ===
def router(state: ResumeState) -> ResumeState:
    stage = state["stage"]
    if stage == "start":
        return {"stage": "collecting_profile"}
    elif stage == "collecting_profile" and has_basic_info(state.get("user_profile", {})):
        return {"stage": "collecting_internship"}
    elif stage == "collecting_internship" and state.get("internship_description"):
        return {"stage": "selecting_style"}
    elif stage == "selecting_style" and state.get("style") and state.get("language"):
        return {"stage": "generating"}
    elif stage == "editing":
        return {"stage": "editing"}
    else:
        return {"stage": stage}


def collect_profile_node(state: ResumeState) -> ResumeState:
    last_msg = state["messages"][-1].content if state.get("messages") else ""
    profile = state.get("user_profile", {})

    # Извлекаем данные профиля агентом Коуч
    try:
        profile = coach_extract_profile(last_msg, profile)
    except Exception as e:
        logger.exception("Profile extraction failed: %s", e)

    question = coach_next_question(profile, have_internship=bool(state.get("internship_description")))

    return {
        "user_profile": profile,
        "messages": [AIMessage(content=question)],
        "stage": "collecting_profile",
    }


def collect_internship_node(state: ResumeState) -> ResumeState:
    # Последнее сообщение — от пользователя
    desc = state["messages"][-1].content
    question = coach_next_question(state.get("user_profile", {}), have_internship=True)
    return {
        "internship_description": desc,
        "messages": [AIMessage(content=question)],
        "stage": "selecting_style",
    }


def select_style_node(state: ResumeState) -> ResumeState:
    msg = state["messages"][-1].content.lower()
    style = "официальный"
    lang = "ru"

    if "креатив" in msg:
        style = "креативный"
    elif "миним" in msg:
        style = "минималистичный"

    if any(k in msg for k in ["англ", "english", "en"]):
        lang = "en"

    return {
        "style": style,
        "language": lang,
        "messages": [AIMessage(content="Писатель: Генерирую ваши документы...")],
        "stage": "generating",
    }


def split_documents(full_text: str) -> (str, str):
    resume = full_text.strip()
    cover = ""
    marker = "МОТИВАЦИОННОЕ ПИСЬМО"
    if marker in full_text:
        parts = full_text.split(marker, 1)
        resume = parts[0].replace("РЕЗЮМЕ", "").strip()
        cover = f"{marker}{parts[1] if len(parts) > 1 else ''}".strip()
    return resume, cover or full_text


def generate_documents_node(state: ResumeState) -> ResumeState:
    profile = state.get("user_profile", {})
    internship = state.get("internship_description", "")
    style = state.get("style", "официальный")
    lang = state.get("language", "ru")

    full_text = writer_generate_documents(profile, internship, style, lang)
    resume, cover = split_documents(full_text)

    reply = (
        "Писатель: Ваши документы готовы!\n\n"
        f"РЕЗЮМЕ:\n{resume}\n\nМОТИВАЦИОННОЕ ПИСЬМО:\n{cover}\n\n"
        "Хотите что-то изменить? Напишите, что поправить (например: «Сделай резюме короче» или «Перепиши письмо в более официальном тоне»)."
    )

    return {
        "resume_text": resume,
        "cover_letter_text": cover,
        "messages": [AIMessage(content=reply)],
        "stage": "editing",
    }


def edit_documents_node(state: ResumeState) -> ResumeState:
    feedback = state["messages"][-1].content
    current_resume = state.get("resume_text") or ""
    current_cover = state.get("cover_letter_text") or ""
    style = state.get("style", "официальный")
    lang = state.get("language", "ru")

    full_text = writer_edit_documents(current_resume, current_cover, feedback, style, lang)
    resume, cover = split_documents(full_text)

    reply = (
        "Писатель: Обновлённые документы:\n\n"
        f"РЕЗЮМЕ:\n{resume}\n\nМОТИВАЦИОННОЕ ПИСЬМО:\n{cover}\n\n"
        "Можно внести ещё правки или завершить."\
    )

    return {
        "resume_text": resume,
        "cover_letter_text": cover,
        "messages": [AIMessage(content=reply)],
        "stage": "editing",
    }


def final_node(state: ResumeState) -> ResumeState:
    return {"messages": [AIMessage(content="Коуч: Спасибо! Документы готовы к отправке. Удачи на стажировке! 🚀")]}


# === Граф ===
def create_resume_agent():
    workflow = StateGraph(ResumeState)

    workflow.add_node("router", router)
    workflow.add_node("collect_profile", collect_profile_node)
    workflow.add_node("collect_internship", collect_internship_node)
    workflow.add_node("select_style", select_style_node)
    workflow.add_node("generate", generate_documents_node)
    workflow.add_node("edit", edit_documents_node)
    workflow.add_node("final", final_node)

    workflow.set_entry_point("router")

    workflow.add_conditional_edges(
        "router",
        lambda s: s["stage"],
        {
            "collecting_profile": "collect_profile",
            "collecting_internship": "collect_internship",
            "selecting_style": "select_style",
            "generating": "generate",
            "editing": "edit",
            "final": "final",
        },
    )

    # После каждого шага — снова в роутер
    workflow.add_edge("collect_profile", "router")
    workflow.add_edge("collect_internship", "router")
    workflow.add_edge("select_style", "router")
    workflow.add_edge("generate", "router")
    workflow.add_edge("edit", "router")
    workflow.add_edge("final", END)

    return workflow.compile()


agent = create_resume_agent()


# === Telegram ===
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    initial_state: ResumeState = {
        "messages": [
            AIMessage(
                content=(
                    "Коуч: Привет! Я помогу создать идеальное резюме и мотивационное письмо.\n\n"
                    "Для начала расскажите о себе: ФИО, вуз, специальность, ключевые навыки."
                )
            )
        ],
        "stage": "start",
        "user_profile": {},
        "internship_description": "",
        "style": "",
        "language": "ru",
        "resume_text": None,
        "cover_letter_text": None,
    }
    context.user_data["state"] = initial_state
    await update.message.reply_text(initial_state["messages"][0].content)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_input = update.message.text
    current_state: Optional[ResumeState] = context.user_data.get("state")

    if current_state is None:
        await start(update, context)
        current_state = context.user_data["state"]

    # Добавляем новое сообщение от пользователя
    current_state["messages"].append(HumanMessage(content=user_input))

    try:
        result: ResumeState = agent.invoke(current_state)
        context.user_data["state"] = result

        # Ответ последнего бота
        # На случай, если последним окажется HumanMessage (не должно) — ищем с конца первый AI
        reply_text = None
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage):
                reply_text = msg.content
                break
        if not reply_text:
            reply_text = result["messages"][-1].content

        await update.message.reply_text((reply_text or "").strip()[:4096])
    except Exception as e:
        logger.exception("Error while handling message: %s", e)
        await update.message.reply_text(f"Ошибка: {e}")


def main():
    if not TELEGRAM_TOKEN:
        raise RuntimeError("TELEGRAM_TOKEN not set")
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    logger.info("Resume Multi-Agent bot is running.")
    app.run_polling()


if __name__ == "__main__":
    main()
