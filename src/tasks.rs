//! Two tools a project offers that touch no files: `todo_write`, the model's task list, which
//! the user sees above the composer, and `ask_user`, a question it can't settle by itself.
//! From haico's `tools/basics.rs` and `ask.rs`.

use crate::store::{Status, Todo};
use serde_json::{Value, json};

pub const TODO: &str = "todo_write";
pub const ASK: &str = "ask_user";

/// The most answers a question may offer: with more, it is a thing to study, not to answer.
const MAX_OPTIONS: usize = 8;

pub fn definition(name: &str) -> Option<Value> {
    let (description, parameters) = match name {
        TODO => (
            "Keep a task list for work of more than a few steps. Write the whole plan at the start, then call it again after each step to mark what is done and what you are on. It is what keeps you from forgetting a requirement halfway or stopping early. Pass the complete list every time: it replaces the last one. Skip it for a request of one or two steps.",
            json!({
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "task": { "type": "string", "description": "What is to be done, in a few words" },
                                "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] }
                            },
                            "required": ["task", "status"]
                        }
                    }
                },
                "required": ["todos"]
            }),
        ),
        ASK => (
            "Ask the user to decide something you can't settle from the request or the code, when the answer changes what you build: two designs that are both reasonable, a requirement that can mean either of two things. Ask when the decision comes up, before you build on a guess. Do not ask what you can find out yourself, nor whether to do what was already asked for. The user picks an option or writes their own answer.",
            json!({
                "type": "object",
                "properties": {
                    "question": { "type": "string", "description": "The question, complete in itself" },
                    "options": { "type": "array", "items": { "type": "string" }, "description": "The two to eight answers you are choosing between, each clear enough to pick from" }
                },
                "required": ["question", "options"]
            }),
        ),
        _ => return None,
    };
    Some(json!({ "type": "function", "function": { "name": name, "description": description, "parameters": parameters } }))
}

/// The list a todo_write call sets, or what is wrong with it.
pub fn todos(args: &Value) -> Result<Vec<Todo>, String> {
    let Some(items) = args["todos"].as_array() else {
        return Err("todo_write needs `todos`, the complete list.".into());
    };
    let mut todos = Vec::new();
    for item in items {
        // Models use the names they were trained with.
        let task = ["task", "content", "title", "description"].iter().find_map(|k| item[*k].as_str()).or(item.as_str());
        let Some(task) = task.map(str::trim).filter(|t| !t.is_empty()) else {
            return Err("Every item needs a `task`.".into());
        };
        let status = item["status"].as_str().unwrap_or("pending").to_lowercase().replace([' ', '-'], "_");
        let status = match status.as_str() {
            "pending" | "todo" | "open" | "not_started" => Status::Open,
            "in_progress" | "doing" | "active" | "current" => Status::Doing,
            "completed" | "complete" | "done" | "finished" => Status::Done,
            other => return Err(format!("`{other}` is not a status. Use pending, in_progress or completed.")),
        };
        todos.push(Todo { task: task.to_string(), status });
    }
    Ok(todos)
}

/// What the model is told about the list it set.
pub fn summary(todos: &[Todo]) -> String {
    let left: Vec<&str> = todos.iter().filter(|t| t.status != Status::Done).map(|t| t.task.as_str()).collect();
    match (todos.len(), left.len()) {
        (0, _) => "The task list is empty now.".into(),
        (n, 0) => format!("All {n} done."),
        (n, open) => format!("{} of {n} done. Still to do: {}", n - open, left.join("; ")),
    }
}

/// A question of the model's to the user.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Question {
    pub text: String,
    pub options: Vec<String>,
}

pub fn question(args: &Value) -> Result<Question, String> {
    let text = args["question"].as_str().unwrap_or_default().trim().to_string();
    if text.is_empty() {
        return Err("ask_user needs a `question`.".into());
    }
    let mut options: Vec<String> = Vec::new();
    for option in args["options"].as_array().into_iter().flatten() {
        // Some models make each an object with a label.
        let option = option.as_str().or(option["label"].as_str()).unwrap_or_default().trim();
        if !option.is_empty() && !options.iter().any(|o| o == option) {
            options.push(option.to_string());
        }
    }
    if options.len() > MAX_OPTIONS {
        return Err(format!(
            "{} options are more than anyone can weigh at once. Offer the {MAX_OPTIONS} that matter; the user can always \
             write their own answer.",
            options.len()
        ));
    }
    Ok(Question { text, options })
}

const ANSWERED: &str = "The user answered: ";
const SETTLED: &str = "\n\nThat is settled; go on with it and do not ask about it again.";

/// The user's answer in the result of a question (`answered`), if they gave one.
pub fn answer_in(result: &str) -> Option<&str> {
    let (answer, _) = result.strip_prefix(ANSWERED)?.rsplit_once(SETTLED)?;
    Some(answer)
}

/// What the model is told of the user's answer; None when they passed on the question.
pub fn answered(answer: Option<&str>) -> String {
    match answer {
        Some(answer) => format!("{ANSWERED}{answer}{SETTLED}"),
        None => "The user leaves it to you. Decide, say in one line which way you went and why, and go on; do not ask again."
            .into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_task_list_is_read_in_the_words_models_use() {
        let list = todos(&json!({ "todos": [
            { "task": "read", "status": "completed" },
            { "content": "write", "status": "in progress" },
            { "task": "test" },
        ] }))
        .unwrap();
        assert_eq!(list.iter().map(|t| t.status).collect::<Vec<_>>(), [Status::Done, Status::Doing, Status::Open]);
        assert_eq!(summary(&list), "1 of 3 done. Still to do: write; test");
        assert!(todos(&json!({ "todos": [{ "task": "x", "status": "maybe" }] })).is_err());
        assert!(todos(&json!({ "todos": [{ "status": "done" }] })).is_err());
        assert!(todos(&json!({})).is_err());
    }

    #[test]
    fn a_question_is_tidied_and_one_with_too_many_answers_refused() {
        let asked = question(&json!({ "question": " Which? ", "options": ["a", " a ", "", { "label": "b" }] })).unwrap();
        assert_eq!((asked.text.as_str(), asked.options.as_slice()), ("Which?", &["a".to_string(), "b".to_string()][..]));
        assert!(question(&json!({ "options": ["a", "b"] })).is_err());
        let many: Vec<String> = (0..9).map(|n| n.to_string()).collect();
        assert!(question(&json!({ "question": "?", "options": many })).unwrap_err().contains("9 options"));
    }
}
