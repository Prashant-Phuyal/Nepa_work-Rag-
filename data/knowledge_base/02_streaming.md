# Server-Sent Events Streaming

## Protocol
Server-Sent Events (SSE) stream UTF-8 text over a long-lived HTTP response with media type `text/event-stream`. Each message contains an optional `event` field and one or more `data` lines, followed by a blank line. SSE is one-way: the server sends events to the browser over a normal HTTP connection.

## Event contract
The query API emits a `metadata` event first, multiple `token` events during generation, and one `done` event. The metadata includes request ID, retrieval latency, and confidence. Each token event contains a text fragment. The done event contains citations, fallback state, token usage, and final timing metrics. An `error` event communicates a failure after streaming has started.

## Proxy configuration
Streaming endpoints should disable buffering with `X-Accel-Buffering: no`, use `Cache-Control: no-cache`, and keep the connection alive. Clients must process lines incrementally rather than waiting for the complete body.
