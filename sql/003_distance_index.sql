-- Shared parcel-edge distance method for the Colorado agent and fixture store.
CREATE INDEX IF NOT EXISTS sites_utm13_idx ON map_agent.sites USING gist (ST_Transform(geom,32613));
