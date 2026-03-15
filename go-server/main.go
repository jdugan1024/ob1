package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/mark3labs/mcp-go/mcp"
	"github.com/mark3labs/mcp-go/server"
	pgvector "github.com/pgvector/pgvector-go"
	pgxvector "github.com/pgvector/pgvector-go/pgx"
)

// ---- Context key ----

type contextKey string

const ctxUserID contextKey = "userID"

// ---- OpenRouter types ----

type embeddingRequest struct {
	Model string `json:"model"`
	Input string `json:"input"`
}

type embeddingResponse struct {
	Data []struct {
		Embedding []float32 `json:"embedding"`
	} `json:"data"`
}

type chatRequest struct {
	Model          string    `json:"model"`
	Messages       []message `json:"messages"`
	ResponseFormat struct {
		Type string `json:"type"`
	} `json:"response_format"`
}

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
}

type thoughtMetadata struct {
	People      []string `json:"people"`
	ActionItems []string `json:"action_items"`
	Dates       []string `json:"dates_mentioned"`
	Topics      []string `json:"topics"`
	Type        string   `json:"type"`
	Source      string   `json:"source,omitempty"`
}

// ---- OpenRouter helpers ----

func getEmbedding(ctx context.Context, apiKey, text string) ([]float32, error) {
	body, _ := json.Marshal(embeddingRequest{
		Model: "openai/text-embedding-3-small",
		Input: text,
	})
	req, _ := http.NewRequestWithContext(ctx, "POST", "https://openrouter.ai/api/v1/embeddings", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+apiKey)
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("embedding API error %d: %s", resp.StatusCode, string(b))
	}

	var result embeddingResponse
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}
	if len(result.Data) == 0 {
		return nil, fmt.Errorf("no embeddings returned")
	}
	return result.Data[0].Embedding, nil
}

func extractMetadata(ctx context.Context, apiKey, text string) (*thoughtMetadata, error) {
	req := chatRequest{
		Model: "openai/gpt-4o-mini",
		Messages: []message{
			{
				Role: "system",
				Content: `Extract metadata from the user's captured thought. Return JSON with:
- "people": array of people mentioned (empty if none)
- "action_items": array of implied to-dos (empty if none)
- "dates_mentioned": array of dates YYYY-MM-DD (empty if none)
- "topics": array of 1-3 short topic tags (always at least one)
- "type": one of "observation", "task", "idea", "reference", "person_note"
Only extract what's explicitly there.`,
			},
			{Role: "user", Content: text},
		},
	}
	req.ResponseFormat.Type = "json_object"

	body, _ := json.Marshal(req)
	httpReq, _ := http.NewRequestWithContext(ctx, "POST", "https://openrouter.ai/api/v1/chat/completions", bytes.NewReader(body))
	httpReq.Header.Set("Authorization", "Bearer "+apiKey)
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	var result chatResponse
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}
	if len(result.Choices) == 0 {
		return &thoughtMetadata{Topics: []string{"uncategorized"}, Type: "observation"}, nil
	}

	var meta thoughtMetadata
	if err := json.Unmarshal([]byte(result.Choices[0].Message.Content), &meta); err != nil {
		return &thoughtMetadata{Topics: []string{"uncategorized"}, Type: "observation"}, nil
	}
	return &meta, nil
}

// ---- App ----

type App struct {
	pool          *pgxpool.Pool
	openRouterKey string
}

// withUserTx begins a transaction, sets app.current_user_id from ctx, runs fn, then commits.
func (a *App) withUserTx(ctx context.Context, fn func(pgx.Tx) error) error {
	userID, ok := ctx.Value(ctxUserID).(string)
	if !ok || userID == "" {
		return fmt.Errorf("no authenticated user in request context")
	}

	tx, err := a.pool.Begin(ctx)
	if err != nil {
		return fmt.Errorf("begin tx: %w", err)
	}
	defer tx.Rollback(ctx)

	if _, err := tx.Exec(ctx, "SET LOCAL app.current_user_id = $1", userID); err != nil {
		return fmt.Errorf("set user context: %w", err)
	}

	if err := fn(tx); err != nil {
		return err
	}
	return tx.Commit(ctx)
}

func toolError(msg string) *mcp.CallToolResult {
	return &mcp.CallToolResult{
		Content: []mcp.Content{mcp.NewTextContent(msg)},
		IsError: true,
	}
}

func textResult(msg string) *mcp.CallToolResult {
	return &mcp.CallToolResult{
		Content: []mcp.Content{mcp.NewTextContent(msg)},
	}
}

// ---- Tool: search_thoughts ----

func (a *App) searchThoughts(ctx context.Context, req mcp.CallToolRequest) (*mcp.CallToolResult, error) {
	query, _ := req.Params.Arguments["query"].(string)
	if query == "" {
		return toolError("query is required"), nil
	}

	limit := 10
	if v, ok := req.Params.Arguments["limit"].(float64); ok && v > 0 {
		limit = int(v)
	}
	threshold := 0.5
	if v, ok := req.Params.Arguments["threshold"].(float64); ok {
		threshold = v
	}

	qEmb, err := getEmbedding(ctx, a.openRouterKey, query)
	if err != nil {
		return toolError("Failed to generate embedding: " + err.Error()), nil
	}

	type result struct {
		Content    string
		Metadata   thoughtMetadata
		Similarity float64
		CreatedAt  time.Time
	}
	var results []result

	err = a.withUserTx(ctx, func(tx pgx.Tx) error {
		rows, err := tx.Query(ctx,
			"SELECT content, metadata, similarity, created_at FROM match_thoughts($1, $2, $3)",
			pgvector.NewVector(qEmb), threshold, limit,
		)
		if err != nil {
			return err
		}
		defer rows.Close()

		for rows.Next() {
			var r result
			var metaRaw []byte
			if err := rows.Scan(&r.Content, &metaRaw, &r.Similarity, &r.CreatedAt); err != nil {
				return err
			}
			json.Unmarshal(metaRaw, &r.Metadata)
			results = append(results, r)
		}
		return rows.Err()
	})
	if err != nil {
		return toolError("Search error: " + err.Error()), nil
	}

	if len(results) == 0 {
		return textResult(fmt.Sprintf(`No thoughts found matching "%s".`, query)), nil
	}

	var sb strings.Builder
	fmt.Fprintf(&sb, "Found %d thought(s):\n\n", len(results))
	for i, r := range results {
		fmt.Fprintf(&sb, "--- Result %d (%.1f%% match) ---\n", i+1, r.Similarity*100)
		fmt.Fprintf(&sb, "Captured: %s\n", r.CreatedAt.Format("2006-01-02"))
		fmt.Fprintf(&sb, "Type: %s\n", r.Metadata.Type)
		if len(r.Metadata.Topics) > 0 {
			fmt.Fprintf(&sb, "Topics: %s\n", strings.Join(r.Metadata.Topics, ", "))
		}
		if len(r.Metadata.People) > 0 {
			fmt.Fprintf(&sb, "People: %s\n", strings.Join(r.Metadata.People, ", "))
		}
		if len(r.Metadata.ActionItems) > 0 {
			fmt.Fprintf(&sb, "Actions: %s\n", strings.Join(r.Metadata.ActionItems, "; "))
		}
		fmt.Fprintf(&sb, "\n%s\n\n", r.Content)
	}

	return textResult(sb.String()), nil
}

// ---- Tool: list_thoughts ----

func (a *App) listThoughts(ctx context.Context, req mcp.CallToolRequest) (*mcp.CallToolResult, error) {
	limit := 10
	if v, ok := req.Params.Arguments["limit"].(float64); ok && v > 0 {
		limit = int(v)
	}
	typeFilter, _   := req.Params.Arguments["type"].(string)
	topicFilter, _  := req.Params.Arguments["topic"].(string)
	personFilter, _ := req.Params.Arguments["person"].(string)
	var days int
	if v, ok := req.Params.Arguments["days"].(float64); ok && v > 0 {
		days = int(v)
	}

	type thought struct {
		Content   string
		Metadata  thoughtMetadata
		CreatedAt time.Time
	}
	var thoughts []thought

	err := a.withUserTx(ctx, func(tx pgx.Tx) error {
		sql := `SELECT content, metadata, created_at FROM thoughts WHERE true`
		args := []any{}
		n := 1

		if typeFilter != "" {
			filterJSON, _ := json.Marshal(map[string]string{"type": typeFilter})
			sql += fmt.Sprintf(" AND metadata @> $%d::jsonb", n)
			args = append(args, string(filterJSON))
			n++
		}
		if topicFilter != "" {
			filterJSON, _ := json.Marshal(map[string][]string{"topics": {topicFilter}})
			sql += fmt.Sprintf(" AND metadata @> $%d::jsonb", n)
			args = append(args, string(filterJSON))
			n++
		}
		if personFilter != "" {
			filterJSON, _ := json.Marshal(map[string][]string{"people": {personFilter}})
			sql += fmt.Sprintf(" AND metadata @> $%d::jsonb", n)
			args = append(args, string(filterJSON))
			n++
		}
		if days > 0 {
			sql += fmt.Sprintf(" AND created_at >= now() - $%d * interval '1 day'", n)
			args = append(args, days)
			n++
		}

		sql += fmt.Sprintf(" ORDER BY created_at DESC LIMIT $%d", n)
		args = append(args, limit)

		rows, err := tx.Query(ctx, sql, args...)
		if err != nil {
			return err
		}
		defer rows.Close()

		for rows.Next() {
			var t thought
			var metaRaw []byte
			if err := rows.Scan(&t.Content, &metaRaw, &t.CreatedAt); err != nil {
				return err
			}
			json.Unmarshal(metaRaw, &t.Metadata)
			thoughts = append(thoughts, t)
		}
		return rows.Err()
	})
	if err != nil {
		return toolError("Error: " + err.Error()), nil
	}

	if len(thoughts) == 0 {
		return textResult("No thoughts found."), nil
	}

	var sb strings.Builder
	fmt.Fprintf(&sb, "%d recent thought(s):\n\n", len(thoughts))
	for i, t := range thoughts {
		ttype := t.Metadata.Type
		if ttype == "" {
			ttype = "??"
		}
		meta := ttype
		if tags := strings.Join(t.Metadata.Topics, ", "); tags != "" {
			meta += " - " + tags
		}
		fmt.Fprintf(&sb, "%d. [%s] (%s)\n   %s\n\n", i+1, t.CreatedAt.Format("2006-01-02"), meta, t.Content)
	}

	return textResult(sb.String()), nil
}

// ---- Tool: thought_stats ----

func (a *App) thoughtStats(ctx context.Context, _ mcp.CallToolRequest) (*mcp.CallToolResult, error) {
	var lines []string

	err := a.withUserTx(ctx, func(tx pgx.Tx) error {
		// Total and date range
		var total int
		var earliest, latest time.Time
		if err := tx.QueryRow(ctx,
			`SELECT COUNT(*), MIN(created_at), MAX(created_at) FROM thoughts`,
		).Scan(&total, &earliest, &latest); err != nil {
			return err
		}

		lines = append(lines, fmt.Sprintf("Total thoughts: %d", total))
		if total > 0 {
			lines = append(lines,
				fmt.Sprintf("Date range: %s → %s", earliest.Format("2006-01-02"), latest.Format("2006-01-02")),
			)
		}

		// By type
		typeRows, err := tx.Query(ctx, `
			SELECT metadata->>'type', COUNT(*)
			FROM thoughts
			WHERE metadata ? 'type'
			GROUP BY 1
			ORDER BY 2 DESC
		`)
		if err != nil {
			return err
		}
		var typeLines []string
		for typeRows.Next() {
			var t string
			var c int
			if err := typeRows.Scan(&t, &c); err != nil {
				typeRows.Close()
				return err
			}
			typeLines = append(typeLines, fmt.Sprintf("  %s: %d", t, c))
		}
		typeRows.Close()
		if err := typeRows.Err(); err != nil {
			return err
		}
		if len(typeLines) > 0 {
			lines = append(lines, "", "Types:")
			lines = append(lines, typeLines...)
		}

		// Top topics
		topicRows, err := tx.Query(ctx, `
			SELECT topic, COUNT(*)
			FROM thoughts, jsonb_array_elements_text(metadata->'topics') AS topic
			WHERE metadata ? 'topics'
			GROUP BY topic
			ORDER BY 2 DESC
			LIMIT 10
		`)
		if err != nil {
			return err
		}
		var topicLines []string
		for topicRows.Next() {
			var t string
			var c int
			if err := topicRows.Scan(&t, &c); err != nil {
				topicRows.Close()
				return err
			}
			topicLines = append(topicLines, fmt.Sprintf("  %s: %d", t, c))
		}
		topicRows.Close()
		if err := topicRows.Err(); err != nil {
			return err
		}
		if len(topicLines) > 0 {
			lines = append(lines, "", "Top topics:")
			lines = append(lines, topicLines...)
		}

		// Top people
		personRows, err := tx.Query(ctx, `
			SELECT person, COUNT(*)
			FROM thoughts, jsonb_array_elements_text(metadata->'people') AS person
			WHERE metadata ? 'people'
			GROUP BY person
			ORDER BY 2 DESC
			LIMIT 10
		`)
		if err != nil {
			return err
		}
		var personLines []string
		for personRows.Next() {
			var p string
			var c int
			if err := personRows.Scan(&p, &c); err != nil {
				personRows.Close()
				return err
			}
			personLines = append(personLines, fmt.Sprintf("  %s: %d", p, c))
		}
		personRows.Close()
		if err := personRows.Err(); err != nil {
			return err
		}
		if len(personLines) > 0 {
			lines = append(lines, "", "People mentioned:")
			lines = append(lines, personLines...)
		}

		return nil
	})
	if err != nil {
		return toolError("Error: " + err.Error()), nil
	}

	return textResult(strings.Join(lines, "\n")), nil
}

// ---- Tool: capture_thought ----

func (a *App) captureThought(ctx context.Context, req mcp.CallToolRequest) (*mcp.CallToolResult, error) {
	content, _ := req.Params.Arguments["content"].(string)
	if content == "" {
		return toolError("content is required"), nil
	}

	// Get embedding and metadata in parallel.
	type embResult  struct{ emb []float32; err error }
	type metaResult struct{ meta *thoughtMetadata; err error }

	embCh  := make(chan embResult, 1)
	metaCh := make(chan metaResult, 1)

	go func() {
		emb, err := getEmbedding(ctx, a.openRouterKey, content)
		embCh <- embResult{emb, err}
	}()
	go func() {
		meta, err := extractMetadata(ctx, a.openRouterKey, content)
		metaCh <- metaResult{meta, err}
	}()

	er := <-embCh
	mr := <-metaCh

	if er.err != nil {
		return toolError("Embedding error: " + er.err.Error()), nil
	}
	if mr.err != nil {
		return toolError("Metadata error: " + mr.err.Error()), nil
	}

	meta := mr.meta
	meta.Source = "mcp"
	metaJSON, _ := json.Marshal(meta)

	err := a.withUserTx(ctx, func(tx pgx.Tx) error {
		_, err := tx.Exec(ctx,
			`INSERT INTO thoughts (user_id, content, embedding, metadata)
			 VALUES (current_setting('app.current_user_id')::uuid, $1, $2, $3)`,
			content, pgvector.NewVector(er.emb), metaJSON,
		)
		return err
	})
	if err != nil {
		return toolError("Failed to capture: " + err.Error()), nil
	}

	var sb strings.Builder
	fmt.Fprintf(&sb, "Captured as %s", meta.Type)
	if len(meta.Topics) > 0 {
		fmt.Fprintf(&sb, " — %s", strings.Join(meta.Topics, ", "))
	}
	if len(meta.People) > 0 {
		fmt.Fprintf(&sb, " | People: %s", strings.Join(meta.People, ", "))
	}
	if len(meta.ActionItems) > 0 {
		fmt.Fprintf(&sb, " | Actions: %s", strings.Join(meta.ActionItems, "; "))
	}

	return textResult(sb.String()), nil
}

// ---- Auth middleware ----

func (a *App) authMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := r.Header.Get("x-brain-key")
		if key == "" {
			key = r.URL.Query().Get("key")
		}
		if key == "" {
			http.Error(w, `{"error":"missing access key"}`, http.StatusUnauthorized)
			return
		}

		var userID string
		err := a.pool.QueryRow(r.Context(),
			"SELECT id::text FROM mcp_users WHERE access_key = $1", key,
		).Scan(&userID)
		if err != nil {
			http.Error(w, `{"error":"invalid access key"}`, http.StatusUnauthorized)
			return
		}

		ctx := context.WithValue(r.Context(), ctxUserID, userID)
		next.ServeHTTP(w, r.WithContext(ctx))
	})
}

// ---- main ----

func main() {
	dbURL := os.Getenv("DATABASE_URL")
	if dbURL == "" {
		log.Fatal("DATABASE_URL is required (e.g. postgres://app_user:password@localhost:5432/openbrain)")
	}
	openRouterKey := os.Getenv("OPENROUTER_API_KEY")
	if openRouterKey == "" {
		log.Fatal("OPENROUTER_API_KEY is required")
	}
	port := os.Getenv("PORT")
	if port == "" {
		port = "8080"
	}

	ctx := context.Background()

	config, err := pgxpool.ParseConfig(dbURL)
	if err != nil {
		log.Fatalf("parse db config: %v", err)
	}
	config.AfterConnect = func(ctx context.Context, conn *pgx.Conn) error {
		return pgxvector.RegisterTypes(ctx, conn)
	}

	pool, err := pgxpool.NewWithConfig(ctx, config)
	if err != nil {
		log.Fatalf("connect to db: %v", err)
	}
	defer pool.Close()

	if err := pool.Ping(ctx); err != nil {
		log.Fatalf("ping db: %v", err)
	}
	log.Println("Connected to database")

	app := &App{pool: pool, openRouterKey: openRouterKey}

	s := server.NewMCPServer("open-brain", "1.0.0")

	s.AddTool(
		mcp.NewTool("search_thoughts",
			mcp.WithDescription("Search captured thoughts by meaning. Use this when the user asks about a topic, person, or idea they've previously captured."),
			mcp.WithString("query",
				mcp.Required(),
				mcp.Description("What to search for"),
			),
			mcp.WithNumber("limit",
				mcp.Description("Max results to return (default 10)"),
			),
			mcp.WithNumber("threshold",
				mcp.Description("Similarity threshold 0–1 (default 0.5). Lower = broader results."),
			),
		),
		app.searchThoughts,
	)

	s.AddTool(
		mcp.NewTool("list_thoughts",
			mcp.WithDescription("List recently captured thoughts with optional filters by type, topic, person, or time range."),
			mcp.WithNumber("limit",
				mcp.Description("Max results (default 10)"),
			),
			mcp.WithString("type",
				mcp.Description("Filter by type: observation, task, idea, reference, person_note"),
			),
			mcp.WithString("topic",
				mcp.Description("Filter by topic tag"),
			),
			mcp.WithString("person",
				mcp.Description("Filter by person mentioned"),
			),
			mcp.WithNumber("days",
				mcp.Description("Only thoughts from the last N days"),
			),
		),
		app.listThoughts,
	)

	s.AddTool(
		mcp.NewTool("thought_stats",
			mcp.WithDescription("Get a summary of all captured thoughts: totals, types, top topics, and people."),
		),
		app.thoughtStats,
	)

	s.AddTool(
		mcp.NewTool("capture_thought",
			mcp.WithDescription("Save a new thought to the Open Brain. Generates an embedding and extracts metadata automatically."),
			mcp.WithString("content",
				mcp.Required(),
				mcp.Description("The thought to capture — a clear, standalone statement that will make sense when retrieved later"),
			),
		),
		app.captureThought,
	)

	mcpHandler := server.NewStreamableHTTPServer(s)

	mux := http.NewServeMux()
	mux.Handle("/", app.authMiddleware(mcpHandler))

	log.Printf("Open Brain MCP server listening on :%s", port)
	if err := http.ListenAndServe(":"+port, mux); err != nil {
		log.Fatal(err)
	}
}
