# -*- coding: utf-8 -*-
import os
import re
from openai import OpenAI
from dotenv import load_dotenv

# ==============================
# Load environment
# ==============================
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("❌ ไม่พบ GROQ_API_KEY ใน environment variable")

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

conversation_history = []
current_order = []
current_lang = "th"

# ==============================
# Initialize Chat
# ==============================
def init_chat(lang_code="th"):
    global conversation_history, current_order, current_lang
    current_lang = lang_code
    conversation_history = []
    current_order = []

    system_prompt = """
คุณคือผู้ช่วยสั่งอาหาร
- ตอบกลับทุกอย่างเป็นภาษาไทย
- หากผู้ใช้ขอคำแนะนำเมนู ให้สุ่มแนะนำ 3 เมนูจาก:
  ต้มยำ, ข้าวผัด, ผัดกะเพรา, ผัดไทย, Pizza, Burger, Steak, Fried Chicken
- เมื่อผู้ใช้สั่งอาหาร ให้แสดงรายการเป็นข้อ ๆ พร้อมจำนวนเสมอ เช่น
  1. ข้าวผัด x2
  2. ต้มยำกุ้ง x1
- แม้มีรายการเดียวก็ต้องใส่เลข 1.
- เมื่อพิมพ์ว่า "สรุปเมนู" ให้สรุปรายการทั้งหมด
- ถ้าพิมพ์ "reset" ให้เริ่มใหม่
- หากประโยคไม่ชัดเจน ให้ถามยืนยัน
"""
    conversation_history.append({
        "role": "system",
        "content": system_prompt
    })

# ==============================
# Order Summary
# ==============================
def summarize_order():
    if not current_order:
        return "ยังไม่มีเมนูที่ถูกสั่ง"

    lines = ["📝 สรุปเมนูที่สั่ง:"]
    for i, item in enumerate(current_order, 1):
        lines.append(f"{i}. {item['name']} x{item['qty']}")
    return "\n".join(lines)

# ==============================
# Extract order
# ==============================
def extract_order(text):
    """
    รองรับ:
    - ข้าวผัด 2
    - ผัดกะเพรา x3
    """
    pattern = r"([ก-๙A-Za-z\s]+)\s*(?:x|X)?\s*(\d+)"
    matches = re.findall(pattern, text)

    orders = []
    for name, qty in matches:
        orders.append({
            "name": name.strip(),
            "qty": int(qty)
        })
    return orders

# ==============================
# Main Chat Function
# ==============================
def chat_with_text(user_input, lang_code="th"):
    global conversation_history, current_order

    if not conversation_history:
        init_chat(lang_code)

    text = user_input.strip().lower()

    if text == "reset":
        init_chat(lang_code)
        return "รีเซ็ตการสนทนาเรียบร้อยแล้ว"

    if text in ["สรุปเมนู", "summary"]:
        return summarize_order()

    # ตรวจจับการสั่งอาหาร
    new_orders = extract_order(user_input)
    if new_orders:
        current_order.extend(new_orders)
        return summarize_order()

    # ส่งเข้า LLM
    conversation_history.append({
        "role": "user",
        "content": user_input
    })

    try:
        response = client.chat.completions.create(
            model="llama3-70b-8192",
            messages=conversation_history,
            temperature=0.7
        )

        reply = response.choices[0].message.content.strip()
        conversation_history.append({
            "role": "assistant",
            "content": reply
        })
        return reply

    except Exception as e:
        return f"❌ เกิดข้อผิดพลาด: {e}"
