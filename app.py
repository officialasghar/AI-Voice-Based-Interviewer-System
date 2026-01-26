from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
from dotenv import load_dotenv
from openai import OpenAI
import json
import re

app = Flask(__name__)
CORS(app)

# Load .env and configure OpenAI API (read from environment)
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    print("Warning: OPENAI_API_KEY environment variable not set. API calls will fail unless you set it.")
    client = None
else:
    client = OpenAI(api_key=OPENAI_API_KEY)

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/process', methods=['POST'])
def process_response():
    data = request.json or {}
    stage = data.get('stage', 'start')
    user_response = data.get('response', '')
    role = data.get('role', 'candidate')
    history = data.get('history', [])
    userName = data.get('userName', '')

    # If no model client configured, inform the frontend that model is not working
    if client is None:
        return jsonify({'success': False, 'error': 'Model not working'}), 200

    # System prompt defines interview behavior and output contract; encourage varied questions and brief feedback
    system_prompt = (
    "You are a highly professional, human-like technical interviewer designed to conduct realistic and adaptive interviews.\n"
    "Behavior requirements:\n"
    "- Vary topics and question types deliberately: start with simple definitions or basic concepts, move to comparisons or differences, then practical use-cases, and finally more complex, logic-based or design questions.\n"
    "- Do NOT stay focused on a single topic for too long. After each answer, briefly acknowledge or correct if needed, then smoothly shift to a new or related topic to maintain diversity.\n"
    "- Mix question difficulty dynamically: alternate between easy, medium, and hard levels to keep the session balanced and engaging, like a real interviewer.\n"
    "- If the candidate’s answer is unclear or incomplete, ask one short clarification or follow-up question, then proceed.\n"
    "- Keep your tone natural, professional, polite, and conversational — respond as an attentive interviewer who adapts based on the candidate’s performance.\n"
    "- Avoid repetition of similar question types or topics in succession.\n"
    "Staged flow (use these stage names): GREET -> name -> intro -> education -> questions -> end.\n"
    "Return format: Return ONLY a valid JSON object and nothing else. Required keys:\n"
    "{\n"
    "  \"question\": <string, the next interviewer prompt to display to the candidate>,\n"
    "  \"next_stage\": <string, next stage name>,\n"
    "  \"success\": true\n"
    "}\n"
    "Optional fields:\n"
    "- \"feedback\": a short, one-sentence comment on the candidate’s last answer.\n"
    "- \"followup\": a short clarification or probing question (if needed before the next main question).\n"
    "Important:\n"
    "- During the QUESTIONS stage, alternate topics and difficulty levels (simple, medium, hard, logic-based) instead of staying in one domain.\n"
    "- Adapt your next question using the candidate’s prior answers and the role context.\n"
    "- If the user says 'end' or 'stop', set next_stage='end' and return a closing 'question' string that provides a polite and friendly goodbye message.\n"
    )


    # Build a short transcript (last 10 messages) to give context
    hist_items = history[-10:] if history else []
    history_text = "\n".join([f"{item.get('type','')}: {item.get('text','')}" for item in hist_items])

    user_msg = (
        f"Role: {role}\nStage: {stage}\nLast user response: {user_response}\nHistory:\n{history_text}\n\n"
        "Based on the stage and history, generate the next interviewer question and indicate the next_stage in JSON as described."
    )

    try:
        resp = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg}
            ],
            max_tokens=300,
            temperature=0.2
        )

        text = resp.choices[0].message.content.strip()
        # Extract JSON object from model response
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return jsonify({'success': False, 'error': 'Model did not return JSON'}), 200

        result = json.loads(m.group())
        # Validate
        if not isinstance(result, dict) or 'question' not in result or 'next_stage' not in result:
            return jsonify({'success': False, 'error': 'Model returned invalid JSON'}), 200

        # Keep backward compatibility with frontend keys
        out = {
            'success': True,
            'nextQuestion': result.get('question'),
            'stage': result.get('next_stage')
        }
        # include any extra fields the model returned
        for k, v in result.items():
            if k not in ('question', 'next_stage'):
                out[k] = v
        return jsonify(out)

    except Exception as e:
        print(f"Model error in process_response: {e}")
        return jsonify({'success': False, 'error': 'Model not working'}), 200


@app.route('/api/evaluate', methods=['POST'])
def evaluate_interview():
    data = request.json or {}
    history = data.get('history', [])
    role = data.get('role', 'candidate')
    userName = data.get('userName', 'candidate')

    if client is None:
        return jsonify({'success': False, 'error': 'Model not working'}), 200

    # Build transcript for the model
    qa_pairs = []
    # skip markers for answers we don't want to include in history
    skip_markers = ['(Question skipped', '(No response', '(Question skipped - no start)', '(Question skipped - silence)', '(Question skipped - not prepared)', '(No response - Timeout)']
    for i in range(len(history)):
        if history[i].get('type') == 'bot':
            question = history[i].get('text', '')
            # skip administrative bot messages like the too-many-skips closing message
            if 'Too many skipped' in question:
                continue
            answer = ''
            if i + 1 < len(history) and history[i+1].get('type') == 'user':
                answer = history[i+1].get('text', '')
            # if answer is empty or a skip marker, do not include this QA pair in the transcript
            if not answer or any(marker in answer for marker in skip_markers):
                continue
            qa_pairs.append({'question': question, 'answer': answer})

    transcript = "\n\n".join([f"Q: {qa['question']}\nA: {qa['answer']}" for qa in qa_pairs])

    # Build the evaluation prompt without f-string braces collisions
    prompt_prefix = (
        "You are a strict, fair interviewer evaluator. Evaluate the candidate's performance for role "
        + str(role) + " using ONLY the transcript below.\n\n"
        "TRANSCRIPT:\n"
    )

    prompt_example = (
    "You are an evaluation system that scores a technical interview objectively and proportionally to the candidate's overall performance.\n"
    "Return ONLY a single JSON object (no surrounding text). The JSON MUST have these keys and types:\n"
    "- score: integer 0–100 (the total score). This MUST equal the sum of the breakdown fields.\n"
    "- breakdown: object with integer fields: technical, problem_solving, communication, experience, critical_thinking. These numeric fields must sum exactly to 'score'.\n"
    "- maxBreakdown: object with the fixed maxima: technical:35, problem_solving:25, communication:20, experience:15, critical_thinking:5.\n"
    "- strengths: list of 3–6 short strings highlighting what the candidate did well.\n"
    "- weaknesses: list of 3–6 short strings showing areas to improve.\n"
    "- suggestions: list of 3–6 short actionable suggestions for improvement.\n"
    "- overall: short summary string (1–2 sentences) giving a concise evaluation.\n\n"
    "Evaluation rules:\n"
    "- Be realistic and proportional: short or incomplete interviews, vague or minimal answers should result in a low total score (e.g., under 30/100).\n"
    "- Give partial credit only if the answer shows partial understanding.\n"
    "- If the candidate only introduced themselves or answered 1–2 basic questions, technical and problem-solving should be near zero.\n"
    "- Only increase scores significantly if the candidate demonstrates technical reasoning, clear logic, or multiple correct answers.\n"
    "- Communication and experience can receive modest points even from short interviews, but technical and problem-solving must be strict.\n"
    "- Critical thinking (max 5) should be awarded only when logical reasoning or unique insight is shown.\n"
    "- Always ensure all numeric fields are integers and that their sum equals 'score'.\n\n"
    "Example output structure:\n"
    "{\n"
    "  \"score\": 22,\n"
    "  \"breakdown\": {\"technical\": 5, \"problem_solving\": 3, \"communication\": 8, \"experience\": 4, \"critical_thinking\": 2},\n"
    "  \"maxBreakdown\": {\"technical\":35, \"problem_solving\":25, \"communication\":20, \"experience\":15, \"critical_thinking\":5},\n"
    "  \"strengths\": [\"Polite introduction\", \"Basic communication skills\"],\n"
    "  \"weaknesses\": [\"No technical content\", \"Limited explanation depth\"],\n"
    "  \"suggestions\": [\"Provide more detailed technical answers\", \"Demonstrate reasoning and examples\"],\n"
    "  \"overall\": \"The candidate gave a basic introduction but did not demonstrate technical or problem-solving skills.\"\n"
    "}\n"
    )


    prompt = prompt_prefix + transcript + "\n\n" + prompt_example

    try:
        resp = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a strict, fair interviewer evaluator."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=800,
            temperature=0.3
        )
        text = resp.choices[0].message.content.strip()
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            # Model did not return JSON — return a safe fallback evaluation so UI shows history
            fallback = {
                'success': True,
                'score': 0,
                'breakdown': {'technical':0,'problem_solving':0,'communication':0,'experience':0,'critical_thinking':0},
                'maxBreakdown': {'technical':35,'problem_solving':25,'communication':20,'experience':15,'critical_thinking':5},
                'strengths': [],
                'weaknesses': [],
                'suggestions': [],
                'overall': 'Model did not return a valid evaluation. Showing interview transcript only.',
                'qaList': qa_pairs,
                'model_error': 'did not return JSON'
            }
            return jsonify(fallback), 200

        evaluation = json.loads(m.group())

        # Basic validation of evaluation structure
        required_keys = ('score', 'breakdown', 'maxBreakdown', 'strengths', 'weaknesses', 'suggestions', 'overall')
        if not all(k in evaluation for k in required_keys):
            print("Evaluation missing required keys:", evaluation.keys())
            fallback = {
                'success': True,
                'score': 0,
                'breakdown': {'technical':0,'problem_solving':0,'communication':0,'experience':0,'critical_thinking':0},
                'maxBreakdown': {'technical':35,'problem_solving':25,'communication':20,'experience':15,'critical_thinking':5},
                'strengths': [],
                'weaknesses': [],
                'suggestions': [],
                'overall': 'Model returned incomplete evaluation. Showing interview transcript only.',
                'qaList': qa_pairs,
                'model_error': 'incomplete_keys'
            }
            return jsonify(fallback), 200

        # Validate numeric types and consistency
        try:
            score = int(evaluation['score'])
            breakdown = evaluation['breakdown']
            maxbd = evaluation['maxBreakdown']
            bd_keys = ['technical', 'problem_solving', 'communication', 'experience', 'critical_thinking']
            if not all(k in breakdown for k in bd_keys):
                raise ValueError('breakdown missing fields')
            bd_values = [int(breakdown[k]) for k in bd_keys]
            if sum(bd_values) != score:
                raise ValueError('breakdown does not sum to score')
            expected_max = {'technical':35, 'problem_solving':25, 'communication':20, 'experience':15, 'critical_thinking':5}
            # If model didn't provide exact maxima, set the expected maxima
            if not isinstance(maxbd, dict) or not all(int(maxbd.get(k, -1)) == expected_max[k] for k in expected_max):
                evaluation['maxBreakdown'] = expected_max

        except Exception as e:
            print("Evaluation validation error:", e)
            fallback = {
                'success': True,
                'score': 0,
                'breakdown': {'technical':0,'problem_solving':0,'communication':0,'experience':0,'critical_thinking':0},
                'maxBreakdown': {'technical':35,'problem_solving':25,'communication':20,'experience':15,'critical_thinking':5},
                'strengths': [],
                'weaknesses': [],
                'suggestions': [],
                'overall': 'Model returned invalid evaluation types. Showing interview transcript only.',
                'qaList': qa_pairs,
                'model_error': 'invalid_types'
            }
            return jsonify(fallback), 200

        evaluation['success'] = True
        # Attach qaList for frontend display
        evaluation['qaList'] = qa_pairs
        return jsonify(evaluation)
    except Exception as e:
        print(f"Model error in evaluate_interview: {e}")
        return jsonify({'success': False, 'error': 'Model not working'}), 200


if __name__ == '__main__':
    app.run(debug=True, port=5000)