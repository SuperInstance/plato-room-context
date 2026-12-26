//! # plato-room-context
//!
//! Context window manager for PLATO rooms. Token budgets, eviction policies,
//! priority stacking, and sliding window management.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};

/// A context entry (message, tile, system prompt, etc.).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextEntry {
    pub id: String,
    pub content: String,
    pub entry_type: EntryType,
    pub tokens: usize,
    pub priority: u8,    // 0=system, 1=high, 2=normal, 3=low
    pub importance: f64, // 0.0-1.0
    pub created_at: f64,
    pub metadata: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum EntryType {
    System,
    User,
    Assistant,
    Tool,
    Tile,
    Instruction,
}

/// Eviction policy.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum EvictionPolicy {
    FIFO,          // oldest first
    LRU,           // same as FIFO: entry access is not tracked
    Priority,      // lowest priority first
    Importance,    // lowest importance first
    SlidingWindow, // same as FIFO: entry access is not tracked
    Hybrid,        // weighted combination
}

/// Context window configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextConfig {
    pub max_tokens: usize,
    pub reserved_system_tokens: usize,
    pub eviction_policy: EvictionPolicy,
    pub chars_per_token: f64,
    pub min_entries: usize,    // never evict below this
    pub importance_decay: f64, // decay importance over time
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            max_tokens: 4096,
            reserved_system_tokens: 256,
            eviction_policy: EvictionPolicy::Hybrid,
            chars_per_token: 4.0,
            min_entries: 2,
            importance_decay: 0.99,
        }
    }
}

/// Context window state.
pub struct RoomContext {
    config: ContextConfig,
    entries: VecDeque<ContextEntry>,
    system_tokens: usize,
    user_tokens: usize,
    total_added: usize,
    total_evicted: usize,
    resize_count: usize,
}

impl RoomContext {
    pub fn new(config: ContextConfig) -> Self {
        Self {
            config,
            entries: VecDeque::new(),
            system_tokens: 0,
            user_tokens: 0,
            total_added: 0,
            total_evicted: 0,
            resize_count: 0,
        }
    }

    /// Add an entry to the context.
    pub fn add(
        &mut self,
        id: &str,
        content: &str,
        entry_type: EntryType,
        priority: u8,
        importance: f64,
    ) -> usize {
        let tokens = self.estimate_tokens(content);
        let entry = ContextEntry {
            id: id.to_string(),
            content: content.to_string(),
            entry_type,
            tokens,
            priority,
            importance: sanitize_importance(importance),
            created_at: now(),
            metadata: HashMap::new(),
        };

        match &entry.entry_type {
            EntryType::System => self.system_tokens += tokens,
            _ => self.user_tokens += tokens,
        }

        self.entries.push_back(entry);
        self.total_added += 1;

        // Evict if over budget
        self.maybe_evict();

        tokens
    }

    /// Add a system prompt (always kept, uses reserved budget).
    pub fn add_system(&mut self, content: &str) -> usize {
        self.add("system", content, EntryType::System, 0, 1.0)
    }

    /// Add a user message.
    pub fn add_user(&mut self, id: &str, content: &str) -> usize {
        self.add(id, content, EntryType::User, 2, 0.5)
    }

    /// Add an assistant response.
    pub fn add_assistant(&mut self, id: &str, content: &str) -> usize {
        self.add(id, content, EntryType::Assistant, 1, 0.7)
    }

    /// Add a tile reference.
    pub fn add_tile(&mut self, tile_id: &str, content: &str, importance: f64) -> usize {
        self.add(tile_id, content, EntryType::Tile, 3, importance)
    }

    /// Get all context entries.
    pub fn entries(&self) -> Vec<&ContextEntry> {
        self.entries.iter().collect()
    }

    /// Get context as a formatted string.
    pub fn format(&self) -> String {
        self.entries
            .iter()
            .map(|e| {
                let prefix = match e.entry_type {
                    EntryType::System => "[SYSTEM]",
                    EntryType::User => "[USER]",
                    EntryType::Assistant => "[ASSISTANT]",
                    EntryType::Tool => "[TOOL]",
                    EntryType::Tile => "[TILE]",
                    EntryType::Instruction => "[INSTRUCTION]",
                };
                format!("{} {}", prefix, e.content)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Get formatted entries of a specific type.
    pub fn entries_by_type(&self, entry_type: &EntryType) -> Vec<&ContextEntry> {
        self.entries
            .iter()
            .filter(|e| &e.entry_type == entry_type)
            .collect()
    }

    /// Current token usage.
    pub fn token_usage(&self) -> TokenUsage {
        let total = self.system_tokens + self.user_tokens;
        TokenUsage {
            system: self.system_tokens,
            user: self.user_tokens,
            total,
            max: self.config.max_tokens,
            available: self.config.max_tokens.saturating_sub(total),
            // A limit of 0 is counted as 1, so content never reads as unused.
            utilization: total as f64 / self.config.max_tokens.max(1) as f64,
        }
    }

    /// Trim to exact token count.
    pub fn trim_to(&mut self, target_tokens: usize) -> usize {
        let target = target_tokens;
        while self.system_tokens + self.user_tokens > target
            && self.entries.len() > self.config.min_entries
        {
            // Remove oldest non-system entry
            let idx = self
                .entries
                .iter()
                .position(|e| e.entry_type != EntryType::System);
            if let Some(idx) = idx {
                if let Some(removed) = self.entries.remove(idx) {
                    match removed.entry_type {
                        EntryType::System => self.system_tokens -= removed.tokens,
                        _ => self.user_tokens -= removed.tokens,
                    }
                    self.total_evicted += 1;
                }
            } else {
                break;
            }
        }
        self.system_tokens + self.user_tokens
    }

    /// Clear all entries (keep system prompts).
    pub fn clear(&mut self) {
        let before = self.entries.len();
        self.entries.retain(|e| e.entry_type == EntryType::System);
        self.total_evicted += before - self.entries.len();
        self.user_tokens = 0;
    }

    /// Full reset including system prompts.
    pub fn reset(&mut self) {
        self.entries.clear();
        self.system_tokens = 0;
        self.user_tokens = 0;
    }

    /// Resize the context window.
    pub fn resize(&mut self, new_max_tokens: usize) {
        self.config.max_tokens = new_max_tokens;
        self.resize_count += 1;
        self.maybe_evict();
    }

    /// Entry count.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Boost importance of an entry.
    pub fn boost(&mut self, id: &str, boost: f64) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) {
            if boost.is_finite() {
                entry.importance = (entry.importance + boost).clamp(0.0, 1.0);
            }
            return true;
        }
        false
    }

    /// Token budget available to non-system content.
    ///
    /// `reserved_system_tokens` are held back for system prompts, and any
    /// system tokens beyond the reservation eat into the user budget too, so
    /// the window never exceeds `max_tokens` in total.
    fn user_budget(&self) -> usize {
        let reserved = self.config.reserved_system_tokens.max(self.system_tokens);
        self.config.max_tokens.saturating_sub(reserved)
    }

    fn maybe_evict(&mut self) {
        let now = now();
        while self.user_tokens > self.user_budget() && self.entries.len() > self.config.min_entries
        {
            let Some(idx) = self.select_eviction_candidate(now) else {
                break;
            };
            if let Some(removed) = self.entries.remove(idx) {
                self.user_tokens = self.user_tokens.saturating_sub(removed.tokens);
                self.total_evicted += 1;
            }
        }
    }

    /// Pick the entry that should be evicted next.
    ///
    /// Every policy breaks ties in favour of the oldest entry.
    fn select_eviction_candidate(&self, now: f64) -> Option<usize> {
        let candidates: Vec<usize> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.entry_type != EntryType::System)
            .map(|(i, _)| i)
            .collect();

        if candidates.is_empty() {
            return None;
        }

        Some(match self.config.eviction_policy {
            // Append-only contexts: the oldest entry is the least recently used.
            EvictionPolicy::FIFO | EvictionPolicy::LRU | EvictionPolicy::SlidingWindow => {
                candidates
                    .iter()
                    .copied()
                    .min_by(|&a, &b| self.compare_age(a, b))
                    .unwrap()
            }
            // Highest priority *number* means the lowest priority class
            // (0=system, 1=high, 2=normal, 3=low), so it is evicted first.
            EvictionPolicy::Priority => candidates
                .iter()
                .copied()
                .min_by(|&a, &b| {
                    let ea = &self.entries[a];
                    let eb = &self.entries[b];
                    eb.priority
                        .cmp(&ea.priority)
                        .then_with(|| self.compare_age(a, b))
                })
                .unwrap(),
            EvictionPolicy::Importance => candidates
                .iter()
                .copied()
                .min_by(|&a, &b| {
                    let ia = self.effective_importance(a, now);
                    let ib = self.effective_importance(b, now);
                    ia.partial_cmp(&ib)
                        .unwrap_or(Ordering::Equal)
                        .then_with(|| self.compare_age(a, b))
                })
                .unwrap(),
            EvictionPolicy::Hybrid => candidates
                .iter()
                .copied()
                .min_by(|&a, &b| {
                    let sa = self.hybrid_score(a, now);
                    let sb = self.hybrid_score(b, now);
                    sa.partial_cmp(&sb)
                        .unwrap_or(Ordering::Equal)
                        .then_with(|| self.compare_age(a, b))
                })
                .unwrap(),
        })
    }

    /// Order two entries by age: the older entry sorts first.
    fn compare_age(&self, a: usize, b: usize) -> Ordering {
        self.entries[a]
            .created_at
            .partial_cmp(&self.entries[b].created_at)
            .unwrap_or(Ordering::Equal)
    }

    /// Importance of an entry after time decay has been applied.
    fn effective_importance(&self, idx: usize, now: f64) -> f64 {
        let entry = &self.entries[idx];
        let age = (now - entry.created_at).max(0.0);
        let decay = if self.config.importance_decay.is_nan() {
            1.0
        } else {
            self.config.importance_decay.clamp(0.0, 1.0)
        };
        entry.importance * decay.powf(age)
    }

    /// Priority decides first; importance, then age, order entries of one priority.
    fn hybrid_score(&self, idx: usize, now: f64) -> f64 {
        let entry = &self.entries[idx];
        let age = (now - entry.created_at).max(0.0);
        // Importance and age together span less than one priority step (100).
        self.effective_importance(idx, now) * 50.0
            - f64::from(entry.priority) * 100.0
            - age / (age + 3600.0) * 30.0
    }

    fn estimate_tokens(&self, text: &str) -> usize {
        let chars_per_token = if self.config.chars_per_token.is_finite() {
            self.config.chars_per_token.max(1.0)
        } else {
            1.0
        };
        (text.chars().count() as f64 / chars_per_token).ceil() as usize
    }

    pub fn stats(&self) -> ContextStats {
        let types: HashMap<String, usize> = self
            .entries
            .iter()
            .map(|e| (format!("{:?}", e.entry_type), 1))
            .fold(HashMap::new(), |mut acc, (k, v)| {
                *acc.entry(k).or_insert(0) += v;
                acc
            });
        ContextStats {
            entries: self.entries.len(),
            total_added: self.total_added,
            total_evicted: self.total_evicted,
            resizes: self.resize_count,
            token_usage: self.token_usage(),
            entry_types: types,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenUsage {
    pub system: usize,
    pub user: usize,
    pub total: usize,
    pub max: usize,
    pub available: usize,
    pub utilization: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextStats {
    pub entries: usize,
    pub total_added: usize,
    pub total_evicted: usize,
    pub resizes: usize,
    pub token_usage: TokenUsage,
    pub entry_types: HashMap<String, usize>,
}

fn sanitize_importance(value: f64) -> f64 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(ctx: &RoomContext) -> Vec<String> {
        ctx.entries().iter().map(|e| e.id.clone()).collect()
    }

    fn has(ctx: &RoomContext, id: &str) -> bool {
        ctx.entries().iter().any(|e| e.id == id)
    }

    #[test]
    fn test_add_and_evict() {
        let config = ContextConfig {
            max_tokens: 100,
            reserved_system_tokens: 0,
            min_entries: 2,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add_system("You are helpful.");
        for i in 0..50 {
            ctx.add_user(&format!("msg-{}", i), &"x".repeat(40));
        }
        assert!(ctx.len() <= 50); // eviction should have kicked in
        let usage = ctx.token_usage();
        assert!(usage.total <= 100, "total {} over budget", usage.total);
        assert!(usage.user <= 100);
        assert!(ctx.stats().total_evicted > 0);
        // system prompts are never evicted
        assert!(ctx
            .entries()
            .iter()
            .any(|e| e.entry_type == EntryType::System));
    }

    #[test]
    fn test_system_protected() {
        let config = ContextConfig {
            max_tokens: 20,
            min_entries: 1,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add_system("System prompt that is quite long to exceed the budget");
        // System prompt should be kept despite exceeding budget
        assert!(ctx
            .entries()
            .iter()
            .any(|e| e.entry_type == EntryType::System));
    }

    #[test]
    fn test_format() {
        let mut ctx = RoomContext::new(ContextConfig::default());
        ctx.add_system("System");
        ctx.add_user("u1", "Hello");
        ctx.add_assistant("a1", "Hi there");
        let formatted = ctx.format();
        assert!(formatted.contains("[SYSTEM]"));
        assert!(formatted.contains("[USER]"));
        assert!(formatted.contains("[ASSISTANT]"));
    }

    #[test]
    fn test_trim() {
        let mut ctx = RoomContext::new(ContextConfig::default());
        for i in 0..20 {
            ctx.add_user(&format!("{}", i), &"hello world ".repeat(10));
        }
        let trimmed = ctx.trim_to(50);
        assert!(trimmed <= 60);
    }

    #[test]
    fn test_boost() {
        let mut ctx = RoomContext::new(ContextConfig::default());
        ctx.add_user("important", "critical info");
        ctx.boost("important", 0.5);
        assert_eq!(
            ctx.entries()
                .iter()
                .find(|e| e.id == "important")
                .unwrap()
                .importance,
            1.0
        );
    }

    #[test]
    fn test_priority_eviction() {
        let config = ContextConfig {
            max_tokens: 30,
            reserved_system_tokens: 0,
            min_entries: 1,
            eviction_policy: EvictionPolicy::Priority,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add_user("low", &"x".repeat(100)); // priority 2
        ctx.add("high", &"y".repeat(100), EntryType::Tile, 3, 0.9); // priority 3 = evict first
                                                                    // The lowest priority class (highest priority number) goes first.
        assert!(has(&ctx, "low"));
        assert!(!has(&ctx, "high"));
    }

    #[test]
    fn test_clear_keeps_system() {
        let mut ctx = RoomContext::new(ContextConfig::default());
        ctx.add_system("System");
        ctx.add_user("u1", "Hello");
        ctx.clear();
        assert_eq!(ctx.len(), 1);
        assert_eq!(ctx.entries()[0].entry_type, EntryType::System);
    }

    #[test]
    fn test_clear_counts_every_evicted_entry() {
        let config = ContextConfig {
            reserved_system_tokens: 0,
            min_entries: 0,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add_system("sys");
        ctx.add_user("u1", "one");
        ctx.add_user("u2", "two");
        ctx.add_user("u3", "three");
        ctx.clear();
        assert_eq!(ctx.len(), 1);
        // Three entries were dropped, not one.
        assert_eq!(ctx.stats().total_evicted, 3);
        assert_eq!(ctx.token_usage().user, 0);
        assert_eq!(ctx.token_usage().system, 1);
    }

    #[test]
    fn test_hybrid_evicts_lowest_priority_class_first() {
        let config = ContextConfig {
            max_tokens: 20,
            reserved_system_tokens: 0,
            min_entries: 1,
            importance_decay: 1.0,
            eviction_policy: EvictionPolicy::Hybrid,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add("high-class", &"a".repeat(40), EntryType::User, 1, 0.5);
        ctx.add("low-class", &"b".repeat(40), EntryType::User, 3, 0.5);
        ctx.add("middle", &"c".repeat(40), EntryType::User, 2, 0.5);
        // Priority 3 is the lowest class and must be dropped before priority 1.
        assert!(has(&ctx, "high-class"));
        assert!(has(&ctx, "middle"));
        assert!(!has(&ctx, "low-class"));
    }

    #[test]
    fn test_hybrid_evicts_least_important_first() {
        let config = ContextConfig {
            max_tokens: 20,
            reserved_system_tokens: 0,
            min_entries: 1,
            importance_decay: 1.0,
            eviction_policy: EvictionPolicy::Hybrid,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add("keep", &"a".repeat(40), EntryType::User, 2, 0.9);
        ctx.add("drop", &"b".repeat(40), EntryType::User, 2, 0.1);
        ctx.add("filler", &"c".repeat(40), EntryType::User, 2, 0.5);
        assert!(has(&ctx, "keep"));
        assert!(has(&ctx, "filler"));
        assert!(!has(&ctx, "drop"));
    }

    #[test]
    fn test_fifo_evicts_oldest_first() {
        let config = ContextConfig {
            max_tokens: 20,
            reserved_system_tokens: 0,
            min_entries: 1,
            eviction_policy: EvictionPolicy::FIFO,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add("first", &"a".repeat(40), EntryType::User, 2, 0.5);
        ctx.add("second", &"b".repeat(40), EntryType::User, 2, 0.5);
        ctx.add("third", &"c".repeat(40), EntryType::User, 2, 0.5);
        assert!(!has(&ctx, "first"));
        assert!(has(&ctx, "second"));
        assert!(has(&ctx, "third"));
    }

    #[test]
    fn test_lru_behaves_like_fifo_for_append_only_contexts() {
        let config = ContextConfig {
            max_tokens: 20,
            reserved_system_tokens: 0,
            min_entries: 1,
            eviction_policy: EvictionPolicy::LRU,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add("first", &"a".repeat(40), EntryType::User, 2, 0.5);
        ctx.add("second", &"b".repeat(40), EntryType::User, 2, 0.5);
        ctx.add("third", &"c".repeat(40), EntryType::User, 2, 0.5);
        assert!(!has(&ctx, "first"));
        assert!(has(&ctx, "third"));
    }

    #[test]
    fn test_sliding_window_keeps_most_recent() {
        let config = ContextConfig {
            max_tokens: 20,
            reserved_system_tokens: 0,
            min_entries: 1,
            eviction_policy: EvictionPolicy::SlidingWindow,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add("first", &"a".repeat(40), EntryType::User, 2, 0.5);
        ctx.add("second", &"b".repeat(40), EntryType::User, 2, 0.5);
        ctx.add("third", &"c".repeat(40), EntryType::User, 2, 0.5);
        assert!(!has(&ctx, "first"));
        assert!(has(&ctx, "second"));
        assert!(has(&ctx, "third"));
    }

    #[test]
    fn test_importance_policy_evicts_least_important_first() {
        let config = ContextConfig {
            max_tokens: 20,
            reserved_system_tokens: 0,
            min_entries: 1,
            importance_decay: 1.0,
            eviction_policy: EvictionPolicy::Importance,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add("keep", &"a".repeat(40), EntryType::Tile, 3, 0.9);
        ctx.add("drop", &"b".repeat(40), EntryType::Tile, 3, 0.1);
        ctx.add("filler", &"c".repeat(40), EntryType::Tile, 3, 0.5);
        assert!(has(&ctx, "keep"));
        assert!(!has(&ctx, "drop"));
        assert!(has(&ctx, "filler"));
    }

    #[test]
    fn test_token_estimate_counts_characters_not_bytes() {
        let config = ContextConfig {
            chars_per_token: 4.0,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        // Five characters, ten bytes.
        let tokens = ctx.add_user("unicode", "ééééé");
        assert_eq!(tokens, 2);
        assert_eq!(ctx.entries()[0].tokens, 2);
    }

    #[test]
    fn test_utilization_without_budget_is_zero() {
        let config = ContextConfig {
            max_tokens: 0,
            reserved_system_tokens: 0,
            min_entries: 0,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add_user("u1", "hello");
        let usage = ctx.token_usage();
        assert_eq!(usage.max, 0);
        assert!(!usage.utilization.is_nan());
        assert_eq!(usage.utilization, 0.0);
    }

    #[test]
    fn test_reserved_system_tokens_are_held_back_from_user_content() {
        let config = ContextConfig {
            max_tokens: 200,
            reserved_system_tokens: 100,
            min_entries: 1,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add_system("sys");
        for i in 0..30 {
            ctx.add_user(&format!("m{}", i), &"x".repeat(40));
        }
        let usage = ctx.token_usage();
        assert!(
            usage.user <= 100,
            "user tokens {} exceed budget",
            usage.user
        );
        assert!(usage.total <= 200);
        assert!(ctx
            .entries()
            .iter()
            .any(|e| e.entry_type == EntryType::System));
    }

    #[test]
    fn test_importance_is_clamped_to_the_unit_range() {
        let mut ctx = RoomContext::new(ContextConfig::default());
        ctx.add("too-high", "x", EntryType::User, 2, 5.0);
        ctx.add("too-low", "x", EntryType::User, 2, -3.0);
        ctx.add("not-a-number", "x", EntryType::User, 2, f64::NAN);
        assert_eq!(ctx.entries()[0].importance, 1.0);
        assert_eq!(ctx.entries()[1].importance, 0.0);
        assert_eq!(ctx.entries()[2].importance, 0.0);
    }

    #[test]
    fn test_boost_ignores_non_finite_amounts() {
        let mut ctx = RoomContext::new(ContextConfig::default());
        ctx.add_user("a", "x");
        assert!(ctx.boost("a", f64::NAN));
        assert_eq!(ctx.entries()[0].importance, 0.5);
        assert!(ctx.boost("a", 0.25));
        assert_eq!(ctx.entries()[0].importance, 0.75);
        assert!(!ctx.boost("missing", 0.5));
    }

    #[test]
    fn test_boost_never_exceeds_one() {
        let mut ctx = RoomContext::new(ContextConfig::default());
        ctx.add_user("a", "x");
        ctx.boost("a", 10.0);
        assert_eq!(ctx.entries()[0].importance, 1.0);
    }

    #[test]
    fn test_stats_counts_entry_types() {
        let mut ctx = RoomContext::new(ContextConfig::default());
        ctx.add_system("s");
        ctx.add_user("u1", "x");
        ctx.add_assistant("a1", "y");
        let stats = ctx.stats();
        assert_eq!(stats.entries, 3);
        assert_eq!(stats.total_added, 3);
        assert_eq!(stats.total_evicted, 0);
        assert_eq!(stats.resizes, 0);
        assert_eq!(stats.entry_types.get("System"), Some(&1));
        assert_eq!(stats.entry_types.get("User"), Some(&1));
        assert_eq!(stats.entry_types.get("Assistant"), Some(&1));
    }

    #[test]
    fn test_entries_by_type_filters() {
        let mut ctx = RoomContext::new(ContextConfig::default());
        ctx.add_system("s");
        ctx.add_user("u1", "x");
        ctx.add_assistant("a1", "y");
        assert_eq!(ctx.entries_by_type(&EntryType::System).len(), 1);
        assert_eq!(ctx.entries_by_type(&EntryType::User).len(), 1);
        assert_eq!(ctx.entries_by_type(&EntryType::Assistant).len(), 1);
        assert_eq!(ctx.entries_by_type(&EntryType::Tile).len(), 0);
    }

    #[test]
    fn test_resize_triggers_eviction() {
        let config = ContextConfig {
            max_tokens: 200,
            reserved_system_tokens: 0,
            min_entries: 1,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        for i in 0..10 {
            ctx.add_user(&format!("m{}", i), &"x".repeat(40));
        }
        assert_eq!(ctx.stats().resizes, 0);
        ctx.resize(50);
        assert_eq!(ctx.stats().resizes, 1);
        assert!(ctx.token_usage().user <= 50);
    }

    #[test]
    fn test_reset_clears_everything() {
        let mut ctx = RoomContext::new(ContextConfig::default());
        ctx.add_system("s");
        ctx.add_user("u1", "x");
        ctx.reset();
        assert!(ctx.is_empty());
        assert_eq!(ctx.len(), 0);
        assert_eq!(ctx.token_usage().total, 0);
    }

    #[test]
    fn test_empty_content_costs_no_tokens() {
        let mut ctx = RoomContext::new(ContextConfig::default());
        let tokens = ctx.add_user("empty", "");
        assert_eq!(tokens, 0);
        assert_eq!(ctx.token_usage().total, 0);
    }

    #[test]
    fn test_add_returns_the_token_count() {
        let mut ctx = RoomContext::new(ContextConfig::default());
        let tokens = ctx.add_user("u", &"x".repeat(40));
        assert_eq!(tokens, 10);
        assert_eq!(ctx.entries()[0].tokens, 10);
    }

    #[test]
    fn test_eviction_never_removes_system_entries() {
        let config = ContextConfig {
            max_tokens: 40,
            reserved_system_tokens: 0,
            min_entries: 0,
            ..Default::default()
        };
        let mut ctx = RoomContext::new(config);
        ctx.add_system("system prompt");
        for i in 0..10 {
            ctx.add_user(&format!("m{}", i), &"x".repeat(40));
        }
        let systems = ctx
            .entries()
            .iter()
            .filter(|e| e.entry_type == EntryType::System)
            .count();
        assert_eq!(systems, 1);
        assert!(has(&ctx, "system"));
        assert!(ctx.token_usage().total <= 40);
    }

    fn small(max: usize, chars_per_token: f64) -> RoomContext {
        RoomContext::new(ContextConfig {
            max_tokens: max,
            reserved_system_tokens: 0,
            min_entries: 0,
            chars_per_token,
            ..Default::default()
        })
    }

    #[test]
    fn age_does_not_outrank_priority() {
        for age in [600.0, 3600.0, 1e9] {
            let mut ctx = small(2, 4.0);
            ctx.add("rule", "abcd", EntryType::Instruction, 1, 0.0);
            ctx.entries[0].created_at -= age;
            ctx.add_tile("junk", "abcd", 1.0);
            ctx.add_tile("junk2", "abcd", 1.0);
            assert!(has(&ctx, "rule"), "age {age}: {:?}", ids(&ctx));
        }
    }

    #[test]
    fn infinite_chars_per_token_does_not_empty_the_budget() {
        let mut ctx = small(10, f64::INFINITY);
        assert_eq!(ctx.add_user("a", "abcd"), 4);
    }

    #[test]
    fn trim_goes_to_the_target_and_cannot_overflow() {
        let mut ctx = small(100, 1.0);
        for i in 0..5 {
            ctx.add_user(&i.to_string(), "abcd");
        }
        assert_eq!(ctx.trim_to(0), 0);
        ctx.config.min_entries = usize::MAX;
        ctx.trim_to(0);
    }

    #[test]
    fn a_full_context_of_no_size_is_not_unused() {
        let mut ctx = small(0, 1.0);
        ctx.add_system("abcd");
        assert!(ctx.token_usage().utilization >= 1.0);
    }
}
