<?php
declare(strict_types=1);

use MongoDB\Driver\BulkWrite;
use MongoDB\Driver\Command;
use MongoDB\Driver\Manager;
use MongoDB\Driver\Query;

final class TrademarkStore
{
    private const COLLECTION = 'trademarks';
    private readonly Manager $manager;

    public function __construct(string $uri, private readonly string $database)
    {
        $this->manager = new Manager($uri, [
            'serverSelectionTimeoutMS' => 1500,
            'connectTimeoutMS' => 1000,
        ]);
    }

    public function ping(): void
    {
        $this->manager->executeCommand('admin', new Command(['ping' => 1]));
    }

    public function register(string $code, string $name): void
    {
        $batch = new BulkWrite();
        // MongoDB's unique _id index also protects simultaneous submissions.
        $batch->insert(['_id' => $code, 'name' => $name]);
        $this->manager->executeBulkWrite($this->namespace(), $batch);
    }

    public function list(): array
    {
        $query = new Query([], ['sort' => ['_id' => 1]]);
        $records = [];
        foreach ($this->manager->executeQuery($this->namespace(), $query) as $document) {
            $records[] = ['code' => $document->_id, 'name' => $document->name];
        }
        return $records;
    }

    private function namespace(): string
    {
        return $this->database . '.' . self::COLLECTION;
    }
}
