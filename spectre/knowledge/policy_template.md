# User-authored coaching preferences (not loaded automatically)

Edit `user_policy.json` with a JSON array. Keep the default empty until you approve the entries. Use one condition, one preference, and the exceptions for each record. Example schema only (no actual user preference):

```json
[{"id":"your_rule_id","condition":"observable situation","prefer":"your chosen action","exceptions":["when this would not apply"]}]
```

Do not put personal information or secrets here. The runtime passes the policy as bounded data, not higher-priority instructions. Recommendations still need actual observation and retrieved knowledge IDs.
